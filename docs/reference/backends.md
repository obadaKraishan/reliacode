# Backends

A backend sends the prompts to a model and brings back the answers. [Backends](../backends.md) in
the guides shows how to set one up for a local or a hosted model, and lists [what each error
means](../backends.md#when-something-goes-wrong).

```{eval-rst}
.. autoclass:: reliacode.OpenAICompatibleBackend
.. autoclass:: reliacode.AnthropicBackend
.. autoclass:: reliacode.FakeBackend
.. autoclass:: reliacode.Response
.. autoclass:: reliacode.RequestParameters
.. autoexception:: reliacode.BackendError
.. autoclass:: reliacode.Backend
```
