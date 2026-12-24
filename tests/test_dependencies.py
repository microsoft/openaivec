from importlib.metadata import metadata, requires
from subprocess import run
from sys import executable
from textwrap import dedent

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet


@pytest.mark.parametrize(
    ("python_version", "supported"),
    [("3.10.0", False), ("3.11.0", True), ("3.12.0", True)],
)
def test_minimum_python_version(python_version: str, supported: bool) -> None:
    requirement = metadata("openaivec")["Requires-Python"]
    assert requirement == ">=3.11"
    assert SpecifierSet(requirement).contains(python_version) is supported


def test_runtime_imports_have_direct_dependencies():
    dependencies = {
        requirement.name.lower().replace("_", "-"): requirement
        for entry in requires("openaivec") or []
        if (requirement := Requirement(entry)).marker is None
    }

    assert {"httpx", "numpy", "pydantic", "typing-extensions"} <= dependencies.keys()
    assert not dependencies["pydantic"].specifier.contains("1.10.0")
    assert "polars" not in dependencies
    assert "pyspark" not in dependencies
    assert "synapseml" not in dependencies


def test_base_package_imports_without_polars():
    run(
        [
            executable,
            "-c",
            dedent("""\
                import sys

                class WithoutPolars:
                    def find_spec(self, fullname, path=None, target=None):
                        if fullname.split(".")[0] == "polars":
                            raise AssertionError("Base import tried to load Polars")

                sys.meta_path.insert(0, WithoutPolars())
                import openaivec
                assert "openaivec.polars_ext" not in sys.modules
                """),
        ],
        check=True,
    )


def test_aiohttp_dependency_excludes_missing_timeout_exceptions():
    dependency = next(
        requirement for entry in requires("openaivec") or [] if (requirement := Requirement(entry)).name == "aiohttp"
    )

    assert not dependency.specifier.contains("3.9.3")


def test_duckdb_dependency_requires_extension_apis():
    dependency = next(
        requirement for entry in requires("openaivec") or [] if (requirement := Requirement(entry)).name == "duckdb"
    )

    assert dependency.marker is None
    assert not dependency.specifier.contains("1.4.0")
    assert dependency.specifier.contains("1.4.1")


@pytest.mark.parametrize(
    ("package_name", "vulnerable_version", "patched_version"),
    [
        ("certifi", "2026.7.22", "2026.10.18"),
        ("pyjwt", "2.13.0", "2.15.0"),
        ("pyjwt", "2.14.0", "2.15.0"),
        ("urllib3", "1.26.0", "2.8.0"),
        ("urllib3", "2.7.0", "2.8.0"),
    ],
)
def test_security_dependencies_exclude_vulnerable_versions(
    package_name: str, vulnerable_version: str, patched_version: str
) -> None:
    dependency = next(
        requirement
        for entry in requires("openaivec") or []
        if (requirement := Requirement(entry)).name.lower() == package_name
    )

    assert not dependency.specifier.contains(vulnerable_version)
    assert dependency.specifier.contains(patched_version)
