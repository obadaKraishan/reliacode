# Reference

Every name that `import reliacode` gives you, by topic. The examples go on from the
[Quickstart](../quickstart.md): they use its files, and its `codebook`, `comments`, `run`,
`ledger`, `codes` and `people`.

- [Codebooks](codebooks.md): [`load_codebook()`](#reliacode.load_codebook),
  [`parse_codebook()`](#reliacode.parse_codebook), [`Codebook`](#reliacode.Codebook),
  [`Variable`](#reliacode.Variable), [`Category`](#reliacode.Category),
  [`Example`](#reliacode.Example), [`CodebookError`](#reliacode.CodebookError),
  [`Problem`](#reliacode.Problem)
- [Coding texts](coding.md): [`code()`](#reliacode.code), [`CodingRun`](#reliacode.CodingRun),
  [`CodingResult`](#reliacode.CodingResult), [`Rule`](#reliacode.Rule)
- [Backends](backends.md): [`OpenAICompatibleBackend`](#reliacode.OpenAICompatibleBackend),
  [`AnthropicBackend`](#reliacode.AnthropicBackend), [`FakeBackend`](#reliacode.FakeBackend),
  [`Response`](#reliacode.Response), [`RequestParameters`](#reliacode.RequestParameters),
  [`BackendError`](#reliacode.BackendError), [`Backend`](#reliacode.Backend)
- [Message Batches](batches.md): [`code_in_batches()`](#reliacode.code_in_batches),
  [`BatchRun`](#reliacode.BatchRun), [`BatchInfo`](#reliacode.BatchInfo),
  [`BatchFailure`](#reliacode.BatchFailure)
- [Ledger](ledger.md): [`Ledger`](#reliacode.Ledger), [`read_ledger()`](#reliacode.read_ledger),
  [`summarize()`](#reliacode.summarize), [`LedgerSummary`](#reliacode.LedgerSummary),
  [`LedgerEntry`](#reliacode.LedgerEntry), [`PriceTable`](#reliacode.PriceTable),
  [`ModelPrice`](#reliacode.ModelPrice), [`Budget`](#reliacode.Budget),
  [`BudgetError`](#reliacode.BudgetError), [`LedgerError`](#reliacode.LedgerError)
- [Reliability](reliability.md): [`read_codes()`](#reliacode.read_codes),
  [`variable_reliability()`](#reliacode.variable_reliability),
  [`codebook_reliability()`](#reliacode.codebook_reliability),
  [`VariableReliability`](#reliacode.VariableReliability),
  [`CodebookReliability`](#reliacode.CodebookReliability), [`Codes`](#reliacode.Codes),
  [`CodesError`](#reliacode.CodesError)
- [Prevalence](prevalence.md): [`variable_prevalence()`](#reliacode.variable_prevalence),
  [`codebook_prevalence()`](#reliacode.codebook_prevalence),
  [`VariablePrevalence`](#reliacode.VariablePrevalence),
  [`CodebookPrevalence`](#reliacode.CodebookPrevalence)
- [Methods text](methods.md): [`methods_text()`](#reliacode.methods_text),
  [`MethodsText`](#reliacode.MethodsText)

Some records hold other records, such as the
[`Agreement`](#reliacode.reliability.Agreement) in a
[`VariableReliability`](#reliacode.VariableReliability). Their entries stand on the same page, under
the path of their module. You meet them in results and need not import them.

```{eval-rst}
.. autodata:: reliacode.__version__
   :no-value:
```
