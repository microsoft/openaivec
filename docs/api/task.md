# Task Module

A `PreparedTask` is a frozen pair of instructions and a response format.
Pass model, transport, and request options when executing the task. Curated
factories return Pydantic response formats with explicit fields, inclusive
bounds where declared, and rejection of unknown fields.

`list_tasks()` returns registry keys in sorted order. A domain argument such
as `"nlp"` or `"nlp."` filters by domain prefix. `get_task_spec(key)` returns
metadata and the default response model. `get_task(key, **kwargs)` passes
options to the corresponding factory, which may construct a customized
response model. Both lookups raise `KeyError` for an unknown key.

The `table.fillna` factory takes a DataFrame and target column with at least
one non-missing value. It uses up to eight example rows by default, within an
estimated 6,000-character and 1,500-token example budget. Construction is
local unless `improve_prompt=True`. Its response has one required `output`
field containing a JSON scalar or `null`. The pandas accessor handles
conversion and writes only missing positions in the target column. See the
[Intelligent Fill notebook](../examples/intelligent_fill.ipynb).

::: openaivec.task
    options:
      show_submodules: false