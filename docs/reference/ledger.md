# Ledger

A ledger keeps one line for every call to a model, and adds up the tokens and the cost. [The
ledger](../ledger.md) has an example from start to finish and says what a line holds and never
holds.

```{eval-rst}
.. autoclass:: reliacode.Ledger
.. autofunction:: reliacode.read_ledger
.. autofunction:: reliacode.summarize
.. autoclass:: reliacode.LedgerSummary
.. autoclass:: reliacode.ledger.Totals
.. autoclass:: reliacode.LedgerEntry
.. autoclass:: reliacode.PriceTable
.. autoclass:: reliacode.ModelPrice
.. autoclass:: reliacode.Budget
.. autoexception:: reliacode.BudgetError
.. autoexception:: reliacode.LedgerError
```
