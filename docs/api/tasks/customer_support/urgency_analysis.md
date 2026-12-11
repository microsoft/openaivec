# Urgency Analysis

Custom `urgency_levels` (level names), `response_times` (one time per level),
and `customer_tiers` (tier names) determine the allowed categorical values in
the returned schema. For example:

```python
from openaivec.task.customer_support import urgency_analysis

task = urgency_analysis(
    urgency_levels={"urgent": "Service outage", "routine": "General inquiry"},
    response_times={"urgent": "within_15_minutes", "routine": "within_2_days"},
    customer_tiers={"vip": "Priority account", "free": "Free plan"},
)
# task.response_format accepts "urgent", "within_15_minutes", and "vip".
```

All three choice sets must be nonempty, and `response_times` must have exactly
the same level keys as `urgency_levels`. Keys and response-time values must
be non-blank strings. The prompt and response schema use the configured labels
verbatim, including labels in languages other than English. Repeated
response-time values produce one allowed value. The response schema validates
each choice independently. The mapping from a level to its recommended response
time is part of the prompt. With all three arguments omitted, the factory uses
the default `UrgencyAnalysis` model.

::: openaivec.task.customer_support.urgency_analysis
