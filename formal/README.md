# Lean contract models

The documentation and PyPI workflows call the same read-only verification
workflow. It builds and audits the Lean models, performs fresh kernel replay,
and compares selected Lean-generated cases with Python at the requested commit.
The documentation workflow then runs a strict MkDocs build. Its generated
[Contract verification page](https://microsoft.github.io/openaivec/verification/)
links published documents and notebooks to the model theorems and implementation
tests. Edit the source inventory in [coverage.json](coverage.json) when adding or
renaming a guide, example, or model theorem.

Run the proof audit and generate the page locally with the version pinned in
[`lean-toolchain`](lean-toolchain). With Elan or a matching Lean distribution on
your path, run these commands from the repository root:

```bash
set -euo pipefail
uv sync --locked --python 3.11 --all-extras --dev --group docs
work="$(mktemp -d)"
bash .github/scripts/verify-contracts.sh "$(git rev-parse HEAD)" "$work/contracts"
uv sync --locked --python 3.11 --group docs --extra polars
python3 formal/render_docs.py "$work/contracts/theorems.json" --evidence "$work/contracts/verified-contracts.json"
uv run --locked --group docs --extra polars mkdocs build --strict -d site
```

[Required.lean](Required.lean) and [Verify.lean](Verify.lean) pin critical theorem
types, declaration kinds and defining modules. Review the meaning of the referenced
definitions separately. [requirements.json](requirements.json) connects each
implementation comparison to its issue, checked statements, source, pytest node
and expected case IDs. Verification rejects skipped tests and missing cases,
and retains the Lean and Python logs, theorem audit, generated cases, and
revision-specific results in the `verified-contracts` artifact. The regular
pytest suite skips generated comparisons when fixtures are absent. The
[Release and CI glossary](../docs/contributor-guide.md#release-and-ci-glossary)
defines the evidence and its role in the release gate.

For Polars, the model treats source row data, schema inspection, SDK replies,
and value conversion as boundary inputs. `singletonBatches` represents
`batch_size=1` with no retries or provider splits; it is not a request-count
claim for real providers. `Polars.Async` models admission, completion, stop,
and join separately. It checks the bound and preservation of the first-seen
prefix, no admission after stop, and row alignment from completed values.
It does not model event-loop scheduling, threads, or remote cancellation.
Serial comparisons retain observed send order across the public `.ai` and `.aio`
frame accessors. Concurrent comparisons record entry to a fake HTTP transport
used by the real async SDK. Either entry order is allowed within the first
saturated wave; later sends, reversed completion, row order, failure, and
cancellation are compared without reordering. The namespace model and fresh
Python imports cover all six slots on `DataFrame`, `LazyFrame`, and `Series`,
including raising the `.aio` warning as an error. The synchronous `Expr.ai`
extension is tested separately because it is outside the six-slot model. Focused Python tests also check
Series parity, concrete dtype conversion, worker-thread preparation, and repeated
cancellation during drain. Run the same Polars tests on Python 3.11 with
`--with 'polars==1.32.3'` to check the floor.

For embedding output columns ([#296](https://github.com/microsoft/openaivec/issues/296)),
`Integrations.EmbeddingColumns` models the running offset and validity of
each row. `read_packFrom` reconstructs rows in order and distinguishes null
rows from present empty vectors. `row_ends_in_buffer` bounds all row ends
with respect to the value buffer. The fixture uses exact integers in place
of floats; the comparisons call the Polars accessors and DuckDB Arrow UDF,
check their actual types and values, and observe request deduplication
through a fake HTTP transport. Neither Lean proof measures allocation or
compares floating-point rounding; the no-boxing regression and the
`benchmarks/embedding_materialization.py` measurements are separate evidence.

The [numeric results contracts](numeric-results.md) compare cosine shape and
row alignment, structured field types in Spark and DuckDB, and direct embedding
result isolation. Floating-point precision, Arrow value conversion, and
ownership of writable NumPy buffers are checked in Python, not proved by the
model.
The [Responses contracts](responses.md) compare parse scope, validation of
inferred cache records, and exact text request estimates. Concrete model
reconstruction and token counting remain implementation checks.

The replay target is `Verify`, which imports every model module. The `--fresh`
mode checks it and its transitive imports from an empty kernel environment.
This also avoids the intermittent native process crash observed on macOS
when replaying each module against separately loaded imports.

[`Verify.lean`](Verify.lean) requires every model module to be imported and
rejects warnings, additional axioms, and theorems depending on axioms outside
Lean's standard `propext`, `Classical.choice`, and `Quot.sound`. The models
describe observable rules at the boundary of the Python library, using
abstract values for SDK responses, rows, clocks, and credentials. The
implementation tests check concrete Python and integration behavior. Provider
access, statistical accuracy, and operational characteristics such as latency
and cost require runtime evidence.
