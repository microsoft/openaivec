# Inquiry Summary

`summary_length` selects a prompt style. The supported styles are `concise`,
`detailed`, and `bullet_points`. Other strings fall back to `concise`. The
Pydantic model validates the returned text, the resolution status, and a
confidence in `[0, 1]`. Sentence counts and bullet formatting are generated
according to the prompt.

::: openaivec.task.customer_support.inquiry_summary
