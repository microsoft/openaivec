# Inquiry Classification

Configured categories, subcategories, routing destinations, and keyword hints
guide the prompt. The response model accepts strings for `category`,
`subcategory`, and `routing`. It restricts `priority` to `low`, `medium`,
`high`, or `urgent`, and confidence to `[0, 1]`. Empty category, routing,
or priority mappings use the defaults.

::: openaivec.task.customer_support.inquiry_classification
