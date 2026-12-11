# Named Entity Recognition Task

The result groups entities into persons, organizations, locations, dates,
money, percentages, and miscellaneous entities. Spans have integer `start`
and `end` positions. Local Pydantic validation allows `confidence` to be missing
or null, and requires any supplied score to be in `[0, 1]`. Offset consistency
with the original text is a property of the generated analysis.

::: openaivec.task.nlp.named_entity_recognition
