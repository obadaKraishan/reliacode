# Coding texts

`code()` gives every text to a model, checks each answer against the codebook and keeps a record of
how each code was obtained. [Backends](../backends.md#how-texts-are-coded) explains how texts are
coded, with one call per variable or one call per text, and
[how a long run goes on after a stop](../backends.md#long-runs-going-on-after-a-stop).

```{eval-rst}
.. autofunction:: reliacode.code
.. autoclass:: reliacode.CodingRun
.. autoclass:: reliacode.CodingResult
.. autoclass:: reliacode.Rule
.. autoclass:: reliacode.coding.Prompt
.. autoclass:: reliacode.coding.UnitPrompt
```
