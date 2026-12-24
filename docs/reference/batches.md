# Message Batches

`code_in_batches()` codes texts through Anthropic's Message Batches API, which takes longer and
costs half as much. [Backends](../backends.md#batches-code_in_batches) explains the rounds, the
state file and what happens after a stop.

```{eval-rst}
.. autofunction:: reliacode.code_in_batches
.. autoclass:: reliacode.BatchRun
.. autoclass:: reliacode.BatchInfo
.. autoclass:: reliacode.BatchFailure
```
