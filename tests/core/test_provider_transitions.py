"""Sequential provider setup, worker selection and ownership (#289)."""

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pandas as pd
import pytest

from openaivec import _provider as provider
from openaivec._schema import SchemaInferer

pytest.importorskip("pyspark")
from openaivec import spark_ext

_URL = "https://example.invalid/openai/v1/"
_KEYS = {"OPENAI_API_KEY": "old", "AZURE_OPENAI_API_KEY": "old", "AZURE_OPENAI_BASE_URL": "https://old.invalid/"}
_IDENTITY = {"AZURE_TENANT_ID": "tenant", "AZURE_CLIENT_ID": "app", "AZURE_CLIENT_SECRET": "ambient"}


class _Client:
    def __init__(self, api_key, base_url=None):
        self.route = api_key
        self.url = base_url
        self.close = Mock()


class _AsyncClient(_Client):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.close = AsyncMock()


@pytest.fixture
def isolated(monkeypatch):
    # Keep SDK/auth boundaries local. Keep the real credential selection and DI graph.
    with monkeypatch.context() as patch:
        patch.setattr(provider, "OpenAI", _Client)
        patch.setattr(provider, "AsyncOpenAI", _AsyncClient)
        patch.setattr(provider.fabric, "is_fabric_environment", lambda: False)
        patch.setattr(provider.fabric, "require_fabric_runtime", lambda: None)
        patch.setattr(provider.fabric, "provide_fabric_client", lambda **kw: _Client("fabric"))
        patch.setattr(provider.fabric, "provide_async_fabric_client", lambda **kw: _AsyncClient(api_key="fabric"))
        for prefix in ("", "Async"):
            patch.setattr(provider, prefix + "DefaultAzureCredential", lambda: "entra")
            patch.setattr(provider, prefix + "ClientSecretCredential", lambda *args: ("principal", *args))
        for name in ("get_bearer_token_provider", "get_async_bearer_token_provider"):
            patch.setattr(provider, name, lambda credential, scope: credential)
        patch.setattr(spark_ext, "pandas_udf", lambda **kwargs: lambda fn: fn)
        patch.setattr(os, "environ", {**_KEYS, "unrelated": "driver"})
        provider.set_default_registrations()
        yield SimpleNamespace(sparkContext=SimpleNamespace(environment={**_KEYS, "unrelated": "worker"}))
    provider.set_default_registrations()


def _configure(spark, name):
    if name == "custom":
        provider.set_client(_Client("custom"))
        provider.set_async_client(_AsyncClient(api_key="custom"))
    elif name == "local-fabric":
        provider.setup_fabric()
    elif name == "fabric":
        spark_ext.setup_fabric(spark)
    elif name == "openai":
        spark_ext.setup(spark, api_key="openai")
    elif name in ("azure", "entra"):
        spark_ext.setup_azure(spark, base_url=_URL, api_key="azure" if name == "azure" else None)
    else:
        assert name == "principal"
        spark_ext.setup_entra_id(spark, _URL, "tenant", "app", "spark-secret")


@pytest.mark.parametrize("previous", ["custom", "local-fabric"])
def test_environment_setup_replaces_driver_clients_without_closing_them(isolated, previous):
    _configure(isolated, previous)
    old = provider.get_client(), provider.get_async_client()
    schema = provider.CONTAINER.resolve(SchemaInferer)
    _configure(isolated, "openai")
    assert provider.get_client().route == provider.get_async_client().route == "openai"
    assert provider.CONTAINER.resolve(SchemaInferer) is not schema
    for client in old:
        client.close.assert_not_called()


def test_setup_preserves_unrelated_services_and_later_environment_edits(isolated):
    provider.CONTAINER.register(object, object)
    other = provider.CONTAINER.resolve(object)
    _configure(isolated, "principal")
    os.environ["AZURE_CLIENT_SECRET"] = "replacement"
    _configure(isolated, "azure")
    assert os.environ["AZURE_CLIENT_SECRET"] == "replacement"
    assert provider.CONTAINER.resolve(object) is other


@pytest.mark.parametrize("ambient", [False, True])
def test_keyless_setup_releases_only_its_own_principal(isolated, ambient):
    worker = isolated.sparkContext.environment
    if ambient:
        os.environ.update(_IDENTITY)
        worker.update(_IDENTITY)
    _configure(isolated, "principal")
    assert provider.get_client().route[-1] == "spark-secret"
    _configure(isolated, "entra")
    for key, value in _IDENTITY.items():
        assert os.environ.get(key) == (value if ambient else None)
        assert worker[key] == (value if ambient else "")
    assert provider.get_client().route == (("principal", "tenant", "app", "ambient") if ambient else "entra")


def test_provider_against_lean(contract_cases, isolated, monkeypatch):
    for case in contract_cases["PROVIDER"]:
        with monkeypatch.context() as patch:
            spark = isolated
            env = {**_KEYS, **(_IDENTITY if case["ambient"] else {})}
            patch.setattr(os, "environ", {**env, "unrelated": "driver"})
            spark.sparkContext.environment = {**env, "unrelated": "worker"}
            provider.set_default_registrations()
            _configure(spark, case["before"])
            previous = provider.get_client(), provider.get_async_client()
            provider.CONTAINER.resolve(SchemaInferer)
            _configure(spark, case["setup"])
            for client in previous:
                client.close.assert_not_called()

            def check(client, role):
                route = client.route
                if isinstance(route, tuple):
                    assert route[-1] == ("ambient" if case["ambient"] else "spark-secret"), case["id"]
                    route = route[0]
                assert route == case[role], case["id"]
                assert client.url == (_URL if route in {"azure", "entra", "principal"} else None), case["id"]

            check(provider.get_client(), "driver")
            check(provider.get_async_client(), "driver")
            assert provider.CONTAINER.resolve(SchemaInferer).client is provider.get_client(), case["id"]
            assert os.environ["unrelated"] == "driver", case["id"]
            assert spark.sparkContext.environment["unrelated"] == "worker", case["id"]

            # Create the real UDF on the driver, then invoke with independent
            # worker registrations and the context's overrides over stale keys.
            udf = spark_ext.embeddings_udf()
            patch.setattr(os, "environ", {**_KEYS, **spark.sparkContext.environment})
            provider.set_default_registrations()
            fabric = Mock(side_effect=provider.fabric.provide_async_fabric_client)
            patch.setattr(spark_ext, "provide_async_fabric_client", fabric)
            clients = []

            async def create(wrapper, inputs):
                clients.append(wrapper.client)
                return [np.ones(1, dtype=np.float32) for _ in inputs]

            patch.setattr(spark_ext.AsyncBatchEmbeddings, "create", create)
            list(udf(iter([pd.Series(["a"]), pd.Series(["b"])] if case["used"] else [])))
            if case["used"]:
                assert len(clients) == 2 and clients[0] is clients[1], case["id"]
                check(clients[0], "worker")
                assert clients[0].close.await_count == int(case["close"]), case["id"]
            else:
                assert not clients and not fabric.called and not case["close"], case["id"]


@pytest.mark.spark
def test_principal_to_keyless_masks_worker_identity(spark_session, reset_environment):
    sc = spark_session.sparkContext
    names = (*_KEYS, *_IDENTITY)
    prior = {name: sc.environment.get(name) for name in names}

    def worker_identity(_):
        from openaivec._provider import _service_principal_credentials

        return _service_principal_credentials() is not None, all(os.getenv(name) == "" for name in _IDENTITY)

    try:
        provider.set_default_registrations()
        for name in names:
            os.environ.pop(name, None)
            sc.environment.pop(name, None)
        _configure(spark_session, "principal")
        assert sc.parallelize([0], 1).map(worker_identity).first() == (True, False)
        _configure(spark_session, "entra")
        assert sc.parallelize([0], 1).map(worker_identity).first() == (False, True)
    finally:
        for name, value in prior.items():
            if value is None:
                sc.environment.pop(name, None)
            else:
                sc.environment[name] = value
        provider.set_default_registrations()


def test_failed_setup_preserves_prior_configuration(isolated):
    _configure(isolated, "principal")
    client = provider.get_client()
    with pytest.raises(ValueError, match="base_url"):
        spark_ext.setup_azure(isolated, api_key="azure")
    assert provider.get_client() is client
    assert (
        os.environ["AZURE_CLIENT_SECRET"] == isolated.sparkContext.environment["AZURE_CLIENT_SECRET"] == "spark-secret"
    )
    _configure(isolated, "fabric")
    assert "AZURE_CLIENT_SECRET" not in os.environ
    assert isolated.sparkContext.environment["AZURE_CLIENT_SECRET"] == ""
    client.close.assert_not_called()
