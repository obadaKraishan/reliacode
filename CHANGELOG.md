# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

The first release. With reliacode, a language model codes texts by your codebook. The package then
measures how far the model agrees with people, and writes what a methods section has to report.

### Added
- **Codebooks** in YAML: variables, nominal or ordinal, with categories, definitions, examples and
  decision rules. A codebook with mistakes is refused, with a list of every problem, its line and
  how to fix it. `content_hash()` gives a fingerprint of the content, to report with the results.
- **Coding** with `code()`: one question for each variable, or one call for all the variables of a
  text, with rules across them. Every answer is checked against the codebook. One that cannot be
  used is asked again once, and is then missing, with the reason.
- **Models:** any server that speaks the OpenAI-compatible protocol, such as Ollama on your own
  computer, vLLM or a hosted service. Claude also through Anthropic's own API, with prompt caching,
  and with `code_in_batches()` for Message Batches at half price.
  - Every answer comes with the model, the settings, the time, and the hashes of the codebook and
    the prompt.
  - An API key is read from an environment variable. No file and no message shows it.
  - A request to your own computer never goes through a proxy.
  - An error says in plain words what happened and what to try.
- **Long runs:** with a state file, the same call goes on after a stop and asks only for what is
  missing. No batch is sent and paid for twice.
- **A ledger** with a line for every call: its tokens, its time, its outcome and, with the prices
  that you give, its cost. It never holds a text, an answer or a key. A budget stops a run before
  it passes a limit.
- **Reliability:** Krippendorff's alpha, nominal and ordinal, for any number of coders, and Cohen's
  kappa for two. Each has a bootstrap interval with a recorded seed, and stands beside the percent
  agreement and each coder's share of each code. A figure that is not defined is missing, with the
  reason, and never 0 or 1.
- **Prevalence:** how common each code is, from a model's codes for all texts and people's codes for
  a random sample, with prediction-powered inference (PPI++). The sample can be simple or
  stratified, with one coder or several, and each estimate stands beside the classical one.
- **A methods text** and its supplement, in Markdown and in LaTeX, from the records of the study. It
  states only what a record holds, and lists what only the author can say.
- **Documentation** at <https://obadakraishan.github.io/reliacode/>: a quickstart, a guide for each
  part, a page on privacy, one on citing reliacode, and a reference of every public name.
- **Two case studies** on texts that people coded before: the tone of 6,322 headlines on the
  economy, with a local and a hosted model, and personal attacks in 6,000 comments, with local
  models only. For each, one command makes every figure again, without a model and without the texts.

It needs Python 3.10 or newer, httpx, pydantic 2 and PyYAML, and runs on Windows, macOS and Linux.
The [history of this file](https://github.com/obadaKraishan/reliacode/commits/main/CHANGELOG.md) has
every step from before the first release.
