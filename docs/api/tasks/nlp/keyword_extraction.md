# Keyword Extraction Task

The result separates keywords and keyphrases. Each entry has text, a score in
`[0, 1]`, and a nonnegative integer frequency. Local Pydantic validation
allows `context` to be missing or null. Ranking by importance is part of the
prompt.

::: openaivec.task.nlp.keyword_extraction
