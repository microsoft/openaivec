# Intent Analysis

The response model validates categorical values for `primary_intent`,
`action_required`, `success_likelihood`, and `resolution_complexity`. It
requires `intent_confidence` in `[0, 1]`. `business_context` guides the prompt.

::: openaivec.task.customer_support.intent_analysis
