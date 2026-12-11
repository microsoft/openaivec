# Lean contract models

The documentation workflow builds and audits the Lean models, compares selected
Lean-generated cases with Python, and runs a strict MkDocs build. Its generated
[Contract verification page](https://microsoft.github.io/openaivec/verification/)
links published documents and notebooks to the model theorems and implementation
tests. Edit the source inventory in [coverage.json](coverage.json) when adding or
renaming a guide, example, or model theorem.

Run the proof audit and generate the page locally with the version pinned in
[`lean-toolchain`](lean-toolchain). With Elan or a matching Lean distribution on
your path, run these commands from the repository root:

```bash
lake --dir formal build
OPENAIVEC_THEOREM_REPORT="$PWD/formal/.lake/theorems.json" \
  sh -c 'cd formal && lake env lean -DwarningAsError=true Verify.lean'
python3 formal/render_docs.py formal/.lake/theorems.json
uv sync --frozen --group docs
uv run --frozen mkdocs build --strict -d site
```

[`Verify.lean`](Verify.lean) requires every model module to be imported and
rejects warnings, additional axioms, and theorems depending on axioms outside
Lean's standard `propext`, `Classical.choice`, and `Quot.sound`. The models
describe observable rules at the boundary of the Python library, using
abstract values for SDK responses, rows, clocks, and credentials. The
implementation tests check concrete Python and integration behavior. Provider
access, statistical accuracy, and operational characteristics such as latency
and cost require runtime evidence.
