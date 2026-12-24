# Coding texts

`code()` gives every text to a model, checks each answer against the codebook and keeps a record of
how each code was obtained. [Backends](../backends.md#how-texts-are-coded) explains how texts are
coded, with one call per variable or one call per text.

```{eval-rst}
.. autofunction:: reliacode.code
.. autoclass:: reliacode.CodingRun
.. autoclass:: reliacode.CodingResult
.. autoclass:: reliacode.Rule
.. autoclass:: reliacode.coding.Prompt
.. autoclass:: reliacode.coding.UnitPrompt
```
