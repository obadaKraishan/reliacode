# Codebooks

A codebook is written in YAML and read with `load_codebook()`. [The codebook
format](../codebook-format.md) has the format itself, the checks and what the content hash covers.

```{eval-rst}
.. autofunction:: reliacode.load_codebook
.. autofunction:: reliacode.parse_codebook
.. autoclass:: reliacode.Codebook
.. autoclass:: reliacode.Variable
.. autoclass:: reliacode.Category
.. autoclass:: reliacode.Example
.. autoexception:: reliacode.CodebookError
.. autoclass:: reliacode.Problem
```
