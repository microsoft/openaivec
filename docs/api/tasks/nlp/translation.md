# Translation Task

`multilingual_translation(target_languages=["ja"])` requests only Japanese
and produces a schema with only the required `ja` field. Pass multiple supported
language codes to request several translations; omitting `target_languages`
preserves the original all-51-language response model (`TranslatedString`).
The resulting JSON field order follows the requested sequence. Empty requests,
duplicate codes, and unknown codes raise `ValueError`. A bare string raises
`TypeError`.

The Icelandic JSON key is `is`: access it in Python as `result.is_`, and use
`result.model_dump(by_alias=True)` to serialize language-code keys. Both
response models also accept `is_` when validating Python-side data.

::: openaivec.task.nlp.translation
