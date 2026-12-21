"""A partition invocation must bound text and media calls together (#285)."""

import asyncio
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from openaivec import SchemaInferenceInput

pytest.importorskip("pyspark")
from openaivec import spark_ext


@pytest.mark.parametrize("structured", [False, True])
def test_mixed_partition_calls_share_sdk_limit(monkeypatch, structured):
    active = peak = 0
    entered = []
    full = asyncio.Event()

    async def request(**options):
        nonlocal active, peak
        payload = options["input"]
        text = isinstance(payload, str)
        if text:
            [message] = json.loads(payload)["user_messages"]
            value = message["body"]
        else:
            value = payload[0]["content"][0]["image_url"]
        entered.append(value)
        active += 1
        peak = max(peak, active)
        try:
            # Hold the first two SDK calls through the next event-loop turn.
            # An independently admitted third call would now exceed the limit.
            if active == 2:
                asyncio.get_running_loop().call_soon(full.set)
            await asyncio.wait_for(full.wait(), timeout=5)
            body = {"instructions": value, "examples": []} if structured else value
            if text:
                body = {"assistant_messages": [{"id": message["id"], "body": body}]}
            if "text_format" in options:
                return SimpleNamespace(output_parsed=options["text_format"].model_validate(body))
            return SimpleNamespace(output_text=body)
        finally:
            active -= 1

    client = SimpleNamespace(responses=SimpleNamespace(parse=request, create=request))
    monkeypatch.setattr(spark_ext, "get_async_client", lambda: client)
    monkeypatch.setattr(spark_ext, "pandas_udf", lambda **kwargs: lambda fn: fn)
    udf = spark_ext.responses_udf(
        "echo",
        model_name="test",
        response_format=SchemaInferenceInput if structured else str,
        multimodal=True,
        max_concurrency=2,
        batch_size=2,
    )
    inputs = pd.Series(["https://example.org/a.png", "https://example.org/b.png", "text"], index=[9, 3, 7])
    # Arrow batches run serially. The second batch should reuse this invocation's cache.
    outputs = list(udf(iter([inputs, inputs])))
    assert peak == 2
    assert active == 0
    assert sorted(entered) == sorted(inputs)
    assert len(outputs) == 2
    for output in outputs:
        result = output["instructions"] if structured else output
        pd.testing.assert_series_equal(result, inputs, check_names=False)
