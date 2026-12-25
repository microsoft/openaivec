"""Expose the registered Polars method names to MkDocs' static API collector."""

from griffe import Alias, ExprAttribute, Extension, Module


class PolarsMethodAliases(Extension):
    """Render namespace assignments as methods without importing the extension."""

    def on_module_members(self, *, mod: Module, **kwargs: object) -> None:
        if mod.path != "openaivec.polars_ext":
            return

        prefix = f"{mod.path}."
        for name in (
            "_DataFrameAI",
            "_LazyFrameAI",
            "_SeriesAI",
            "_ExprAI",
            "_DataFrameAIO",
            "_LazyFrameAIO",
            "_SeriesAIO",
        ):
            namespace = mod[name]
            for attribute in list(namespace.attributes.values()):
                value = attribute.value
                if isinstance(value, ExprAttribute) and value.canonical_path.startswith(prefix):
                    target = mod[value.canonical_path.removeprefix(prefix)]
                    if target.is_function:
                        namespace.set_member(attribute.name, Alias(attribute.name, target, lineno=attribute.lineno))
