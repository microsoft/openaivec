# Contributor Guidelines

Refer to [AGENTS.md](https://github.com/microsoft/openaivec/blob/main/AGENTS.md) in the repository root for the authoritative contributor guide.

## Contributors

Thank you to everyone who contributes to openaivec. This alphabetical snapshot
lists public accounts reported by GitHub and does not capture every contribution.

- [@mangeshraut712](https://github.com/mangeshraut712)
- [@microsoftopensource](https://github.com/microsoftopensource)
- [@piroyoung](https://github.com/piroyoung)
- [@tokihiko-tsurumoto](https://github.com/tokihiko-tsurumoto)

See the [GitHub Contributors graph](https://github.com/microsoft/openaivec/graphs/contributors)
for the current view.

## Validate documentation

Use the [Lean and MkDocs build commands](https://github.com/microsoft/openaivec/tree/main/formal)
to verify the models, generate the [contract verification page](verification.md),
and check links and docstrings. When a guide, notebook, or model theorem changes,
update its entry in the coverage inventory.

CI generates the verification page before building MkDocs. Pull requests
attach the built site as a documentation preview. Builds on `main` and version
tags publish to Pages after verification and the strict site build succeed.

## Updating dependencies safely

Use `uv lock --upgrade-package NAME` for targeted dependency updates, then
validate with `uv sync --locked --all-extras --dev` and the relevant tests.
Keep GitHub Actions pinned to full commit SHAs when updating their versions.

The lockfile protects repository environments, but PyPI installations use the
package's published dependency metadata instead. Declare security minimums in
`project.dependencies` when an upstream dependency still permits vulnerable
transitive versions. Require `certifi>=2026.10.18`, `pyjwt>=2.15.0`, and
`urllib3>=2.8.0` at runtime; notebook tooling requires `pillow>=13.0.0` and
`tornado>=6.6` in the development group, and documentation requires
`nbconvert>=7.17.2`. The library and all tooling require Python 3.11 or newer.
Keep notebook-only dependencies out of the runtime metadata.

urllib3 2.8.0 separates HTTPS forwarding-proxy TLS settings from destination
settings. Configure proxy certificates through `proxy_ssl_context` and proxy
identity checks through `proxy_assert_hostname` or `proxy_assert_fingerprint`;
destination client certificates and identity overrides no longer apply to
the proxy connection.

### Check runtime minima

The locked suite remains the main compatibility check. The separate Python 3.11
runtime minima matrix uses fresh environments for `core` (including pandas and
DuckDB), `polars`, and `spark` (Java 17 in CI). It resolves the lowest
compatible direct runtime dependencies without the development group or the
lockfile, then installs the resolved set and a local project wheel. A transitive
constraint can raise an individual resolved version above its declared lower
bound. The report retains the resolved and installed versions; a dependency
resolution failure, unavailable compatible wheel, installation failure, and
runtime smoke failure are reported at separate steps. PySpark 4.0.0 is a source
distribution only; `spark` makes that one explicit exception to wheel-only
dependency installation. The venv and project wheel are discarded afterward.

Run the same offline behavior checks (package downloads still need access to an
index) from the repository root:

```bash
for profile in core polars spark; do
  work="$(mktemp -d)"
  python3 .github/scripts/runtime_minima.py "$profile" "$work/minima"
done
```

For the DuckDB minimum, Python 3.11 Linux x86-64 wheels for 1.0.0 and 1.4.0
installed but failed to import `duckdb.func`. Wheels for 1.4.1 and the locked
1.5.5 passed extension import, an Arrow token-count UDF, typed DDL, and a cache
round trip. The package metadata excludes the unsupported versions.

### Compare deterministic Python coverage

The deterministic suite reports line and branch coverage of `src/openaivec` on
PRs and `main`. Compare `coverage.json` in the `python-coverage-<commit>` artifacts using
the same Python version, lock, and test selector. Review module-level changes and
the missing lines and branches in the job summary, especially where behavior
changed. PR runs on GitHub use the prospective merge commit. The summary records
skips, including comparisons that require generated Lean fixtures. Those
comparisons run in verification CI instead; `slow` and `requires_api` tests are
deselected. No coverage service, provider credentials, or percentage gate is
required.

The initial `main` coverage baseline at
[`58a5b54`](https://github.com/microsoft/openaivec/commit/58a5b54ddb1b41930806548838f732c047437e7b)
on Linux x86-64, Python 3.11, and coverage.py 7.18.0 was **94.2% line coverage**
(4,208/4,468) and **86.0% branch coverage** (1,080/1,256). This is a comparison
point, not a threshold.

For the offline Spark tests, CI uses Java 17 and the locked Python interpreter
for both driver and worker. Select Java 17 in `JAVA_HOME` to reproduce them
locally.

```bash
uv sync --locked --python 3.11 --all-extras --dev
reports="$(mktemp -d)"
PYSPARK_PYTHON="$PWD/.venv/bin/python" PYTHON_DOTENV_DISABLED=1 \
  uv run --locked --python 3.11 --all-extras python -m coverage run \
  -m pytest -m "not slow and not requires_api" --junitxml="$reports/pytest.xml"
uv run --locked --python 3.11 --all-extras python -m coverage json -o "$reports/coverage.json"
python3 .github/scripts/python-coverage-summary.py "$reports/coverage.json" "$reports/pytest.xml"
```

## Publishing a package release

Once the intended changes are merged into `main`, create and push a `vX.Y.Z`
release tag pointing to that commit. The PyPI workflow runs Ruff, `uv run ty check`,
and the full test suite on Python 3.11 and 3.12. The `integration` environment must provide
`OPENAI_API_KEY` for the full suite; the `pypi` environment supplies the
trusted-publishing configuration. Both a tag push and a manual dispatch must
pass the release gate for the release commit. The gate requires successful
Python validation and verification evidence from a pinned Lean build,
declaration audit, fresh kernel replay, and Python conformance at that commit.
A failed, skipped or cancelled verification, missing evidence, or revision
mismatch prevents publishing. Pages deployment is not part of the release gate.

The workflow builds one wheel and one sdist from the release commit. The
distribution smoke installs each separately, checks its version and import
location, validates installed dependencies, and runs credential-free behavior
checks. The digest receipt and both smoke-tested distributions are stored as a
workflow artifact. The publishing job downloads that artifact without
rebuilding and checks the receipt before signing and uploading its bytes.
Confirm that the workflow, PyPI version, and GitHub Release assets succeeded
before announcing the release.
The GitHub Release contains the wheel, sdist, and their cosign bundles; any
`.publish.attestation` sidecars generated by the PyPI publishing action in
the distribution directory are not GitHub Release assets.

If a tagged publish fails because the workflow itself needs repair, do not
move or re-create the tag. Merge the workflow fix into `main`, then manually
run **Publish to PyPI** from `main`, providing the existing `release_tag` and
its full `expected_commit` (from `git rev-list -n 1 vX.Y.Z`). The manual run
uses the workflow commit on `main` for its workflow and helper scripts, but
revalidates and builds the exact release commit. After successfully
uploading the distributions, it also removes assets with a mismatched package
version from a previously incomplete GitHub Release. Do not retry a publish
that already succeeded on PyPI; PyPI does not permit replacing distributions.

### Dry run without publishing

Run the [Lean verification commands](https://github.com/microsoft/openaivec/tree/main/formal)
at a clean candidate commit, and exercise the release gate refusal cases with
`PYTHON_DOTENV_DISABLED=1 uv run --locked pytest tests/test_release_verification.py`.
The following distribution dry run uses a disposable version without creating a
tag, signing, or publishing:

```bash
work="$(mktemp -d)"
revision="$(git rev-parse HEAD)"
UV_DYNAMIC_VERSIONING_BYPASS=0.0.0 uv build --python 3.11 --out-dir "$work/dist"
python3 .github/scripts/release_artifacts.py smoke "$work" v0.0.0 "$revision"
python3 .github/scripts/release_artifacts.py verify "$work" v0.0.0 "$revision"
```

### Release and CI glossary

| ID | Term | Meaning | Use |
| --- | --- | --- | --- |
| CI-G01 | release tag | A `vX.Y.Z` Git tag. Its numeric version must match both distributions and both installations. | Publishing, dry run |
| CI-G02 | release commit | The full commit SHA (checked-out `HEAD`) to which the release tag resolves, even on dispatch from `main`. | Publishing, verification evidence |
| CI-G03 | release gate | The conditions for allowing publication: successful Python validation, same-commit Lean/Python verification, and verified distribution bytes. | Publishing, dry run |
| CI-G04 | verification evidence | Audit, replay and comparison logs, generated cases and results from one run, bound to its checked-out commit. A skipped or empty required comparison does not count. | Publishing, Lean verification |
| CI-G05 | wheel | The prebuilt Python distribution in a `.whl` file. | Runtime minima, publishing |
| CI-G06 | distribution smoke | Installing the wheel and sdist separately from their files into fresh runtime environments, then checking package identity and local behavior. | Publishing, dry run |
| CI-G07 | digest receipt | The two distribution filenames and SHA-256 digests, with the release tag and release commit, recorded after the distribution smoke passes. | Publishing, dry run |
| CI-G08 | locked suite | Tests and tools run with the dependency versions selected by the committed `uv.lock`. | Runtime minima, Python coverage |
| CI-G09 | runtime minima | The lowest compatible direct dependency selection for one Python 3.11 profile, with compatible transitive versions and no development group. | Runtime minima |
| CI-G10 | line coverage | Executed statements over measured statements in `src/openaivec`. | Python coverage |
| CI-G11 | branch coverage | Taken execution branches over measured branches in `src/openaivec`. | Python coverage |
| CI-G12 | sdist | The source distribution in a `.tar.gz` file, built in isolation when installed. | Runtime minima, publishing |
| CI-G13 | pinned Lean build | The model build with the `formal/lean-toolchain` version; hosted CI also checks its toolchain archive digest. | Publishing, Lean verification |
| CI-G14 | declaration audit | The check of imported model declarations, including required theorem names, types, and permitted axioms. | Publishing, Lean verification |
| CI-G15 | fresh kernel replay | Rechecking `Verify` and its transitive imports in an empty Lean kernel environment. | Publishing, Lean verification |
| CI-G16 | Python conformance | Required Python comparisons against Lean-generated cases, with missing or skipped comparisons rejected. | Publishing, Lean verification |
| CI-G17 | workflow commit | The commit supplying workflow definitions and their helper scripts. It can differ from the release commit on manual dispatch. | Publishing |
| CI-G18 | deterministic suite | The locked suite filtered by `not slow and not requires_api`, without live provider calls or the generated Lean fixtures. | Python coverage |
| CI-G19 | coverage baseline | The line and branch counts measured on a named `main` commit with a recorded environment and test selector; a comparison point, not a threshold. | Python coverage |
