# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Package skeleton: a uv project with a src layout, a hatchling build, Python >=3.10, pydantic and
  PyYAML at runtime, and ruff, pytest and pytest-cov for development. MIT license.
- README with the project goal, its status, the planned modules and an AI-use disclosure.
- CONTRIBUTING, a code of conduct (Contributor Covenant 2.1), the public roadmap
  (`docs/roadmap.md`) and GitHub Actions CI running ruff and pytest on Python 3.10 to 3.13.
- Codebook format (S1):
  - `reliacode.Codebook`, `Variable`, `Category` and `Example`: immutable pydantic models for
    variables, categories, definitions, examples, decision rules and optional ordinal levels.
  - `reliacode.load_codebook(path)` and `reliacode.parse_codebook(text)` read YAML. Duplicate
    keys are refused rather than silently overwritten.
  - `reliacode.CodebookError` lists every problem at once, in file order. Each entry gives the
    line, the variable and category, and a plain-language fix, including spelling suggestions
    for unknown fields and a hint for YAML's yes/no booleans.
  - `Codebook.content_hash()`: a SHA-256 fingerprint of the codebook's content, hash version 1.
    It ignores formatting, key order, comments and written-out defaults, and changes with any
    change in content or order. `Codebook.canonical_json()` returns the exact text hashed.
  - Example codebooks `examples/codebooks/news_frames.yaml` (adapted from Semetko and
    Valkenburg, 2000) and `examples/codebooks/incivility.yaml` (adapted from Coe, Kenski and
    Rains, 2014, plus an ordinal severity scale).
  - `docs/codebook-format.md`: the format, the checks, YAML pitfalls and the hash recipe.
- A Workflow section in CONTRIBUTING: `main` is protected, and changes go through one pull
  request per issue, merged with a merge commit once CI is green.
- Backend adapter and the `code()` runner:
  - `reliacode.code(codebook, texts, backend=...)` codes every text for every variable (or the
    ones named), one variable at a time, with a prompt built from the codebook. Each answer must
    be a JSON object whose code is exactly one of the variable's codes. An answer that cannot be
    used is asked again once (`attempts=2`), then recorded as missing with the reason and every
    raw answer kept.
  - `reliacode.CodingResult` and `reliacode.CodingRun` record, for every result, the model, the
    endpoint, the parameters, the codebook's content hash, the prompt hash and the time, with
    `table()` (one row per text) and `missing()`.
  - The prompt hash (prompt recipe version 1) covers the prompt, the message templates and the
    JSON Schema of the answer. `reliacode.coding.build_prompt()` shows the exact prompt.
  - `reliacode.OpenAICompatibleBackend` for any `/v1/chat/completions` endpoint (Ollama, vLLM,
    LM Studio, llama.cpp, OpenRouter and other hosted services), with no vendor library:
    temperature 0 by default, an optional seed and token limit, structured output through
    `response_format` (which can be turned off), a timeout, and retries with growing waits on
    "too many requests", server errors, timeouts and broken connections.
  - The API key is read from the environment variable named by `api_key_env` each time a
    request is sent, and goes only into the Authorization header. It is never stored, logged,
    shown in an error or kept in a result.
  - `reliacode.Response` and `reliacode.RequestParameters`: an immutable record of each answer
    (text, model, parameters, token counts, finish reason, server ids, latency, tries, UTC
    time). Token counts the server does not report are `None`, never zero.
  - `reliacode.BackendError`, in plain words, with a `reason` for each kind of problem: no
    server, model not found, no endpoint, missing or refused key, bad request, redirect, rate
    limit, server error, timeout, broken connection and unexpected answer.
  - `reliacode.FakeBackend`, with scripted answers, for testing code that uses reliacode.
  - `reliacode.Backend`, the interface any backend can implement.
  - `docs/backends.md`: a local example, a hosted example, the privacy risk of hosted services,
    the settings, the records, the errors and testing with `FakeBackend`.
- A new runtime dependency, `httpx` (>=0.27, <1), for the HTTP requests. The standard library's
  `urllib` could send them, but httpx lets the tests run the real client code through a mock
  transport with no network, brings its own certificates so HTTPS works on Python installs that
  lack them (such as the python.org installers on macOS), reuses connections across thousands
  of requests, and has clear timeouts and errors to turn into plain words. It brings anyio,
  certifi, h11, httpcore and idna.
- The tests block all network access, so no test can reach a real server.
- Token and cost ledger:
  - `reliacode.Ledger(path, prices=..., budget=...)` records every call of `code()` (pass
    `ledger=ledger`), second asks and failures included. The record is a JSON Lines file with
    one line per call, flushed as each call ends and never rewritten.
  - `reliacode.LedgerEntry` is one line, ledger version 1. It holds the time, the outcome, the
    model asked for and returned, the settings, the token counts the server reported, the
    latency, the ids, the tries, the kind of problem for a failed call, and the codebook hash,
    prompt hash, variable, text hash and text length. It never holds the coded text, the
    messages, the answer, the key or a server's error message.
  - A token count the server did not report stays missing, never zero and never estimated.
  - `reliacode.read_ledger(path)` reads a ledger back. `reliacode.LedgerError` lists every line
    that cannot be read, by its number.
  - `reliacode.PriceTable` and `reliacode.ModelPrice`: the prices the user read, with a currency
    and a date. The package ships no prices. A call with a missing count, or a model with no
    price, has no cost; a local model listed at 0 costs 0 and its tokens still count.
  - `reliacode.Budget` sets a limit on cost, tokens or calls, checked before each call. When a
    call would pass the limit, `reliacode.BudgetError` says what the limit is, what has been
    used and how to raise it, and carries the results finished before the stop. A limit that
    cannot be kept (a cost limit for a model with no price, or a token limit after an answer
    without counts) is refused.
  - `reliacode.summarize()` and `Ledger.summary()` return a `reliacode.LedgerSummary` with totals
    in all, by model and by variable, and per-text averages. Each total says how many calls it
    could not count. The summary also gives the first and last times, the hashes seen and the
    prices used. `to_csv()` and `to_json()` export it.
  - `FakeBackend(..., tokens=...)` reports scripted token counts, to test a budget.
  - `docs/ledger.md`: the file, what it never holds, prices, budgets, the summary and reporting
    cost in a paper.
- Reliability, with no new dependency:
  - `reliacode.read_codes(codebook, source, run=...)` reads the codes to compare into a
    `reliacode.Codes` record: human codes from a CSV file in long form (`unit`, `coder`,
    `variable`, `value`) or from rows such as a data frame's records, and the codes of a
    `CodingRun` as the coder `"model"` (or several runs by name). Every value is checked against
    the codebook, and `reliacode.CodesError` lists every problem in file order with its line,
    unit, coder and variable. An empty value is missing, never a category.
  - `reliacode.variable_reliability(codebook, codes, variable)` gives Krippendorff's alpha
    (nominal, or ordinal with the ranks from the codebook's levels) for any number of coders,
    with missing values, and unweighted Cohen's kappa for exactly two coders. Beside each figure
    are the percent agreement, the numbers of units and pairable values, and each coder's counts
    and shares of each code.
  - Each figure has a percentile bootstrap interval over units: `resamples` (2,000 by default),
    `seed` and `confidence` (0.95) are arguments and are recorded in the result. Without a seed,
    one is drawn and recorded. The same seed gives the same interval on every supported Python.
  - A figure that is not defined is `None` with a reason in plain words, never 0 or 1. Notes say
    when every pair agrees (the interval collapses to [1, 1]), when an interval collapses, and
    how many resamples gave no value.
  - `reliacode.codebook_reliability(codebook, codes)` does this for every variable with one seed
    and returns a `reliacode.CodebookReliability` with `table()` for data frames;
    `reliacode.VariableReliability` holds one variable's result.
  - Tested against the worked examples of Krippendorff (2011), the `krippendorff` package and
    scikit-learn on fixed tables (computed once by `tests/reference/`), published kappa examples
    (SAS/STAT's agreement study; Bland, 2015), exact implementations from the definitions, and a
    coverage simulation.
  - `docs/reliability.md`: an example from start to finish, what each figure means, the interval
    and its seed, the undefined cases, and reporting reliability in a methods section.
- Request fields for `OpenAICompatibleBackend`, with no new dependency:
  - `temperature=None` leaves the temperature out of the request, for models that refuse it;
    the record's `parameters.temperature` is then `None`. The default stays 0. A server that
    says a temperature is not supported gets the hint `temperature=None` in the error.
  - `extra_body={...}` sends extra request fields as given, such as `reasoning_effort`,
    `thinking` or `chat_template_kwargs`, and records them in `RequestParameters.extra_body`,
    so in every response and every ledger line. Fields the backend sets itself are refused, and
    so is any field, at any depth, whose name looks like a credential (key, token, secret,
    password or authorization; a count such as `max_completion_tokens` is not one). The refusal
    comes before any request and never shows the value, and a record refuses such a field too.
  - `Response.reasoning_tokens` and the ledger line's `reasoning_tokens` count the reasoning
    tokens when the server reports them (`usage.completion_tokens_details.reasoning_tokens`).
    A missing count stays `None`, never 0.
  - `docs/backends.md` quotes what Anthropic's OpenAI-compatible endpoint and vLLM's server
    accept, as their documentation read on 2026-11-24 says, with an example from start to finish.
- One call per unit, a second recipe beside one call per variable:
  - `code(..., recipe="per_unit")` asks for all the variables of a text (or the ones named) in
    one call, and reads one JSON object with one code per variable, each checked against its
    variable's codes. The answer's JSON Schema is sent where the backend takes one.
  - `reliacode.Rule(text, variables, check)` gives rules across variables, with
    `code(..., recipe="per_unit", rules=[...])`. They are stated in the prompt and checked in
    each answer. The codebook format does not change.
  - A broken answer (not JSON, a variable missing, an unknown code, or a broken rule) is asked
    once more, with each problem named and the text never quoted. The last answer decides: a
    variable still unusable is missing with its reason, a broken rule makes the variables it
    names missing, and the others keep their codes.
  - The results stay one per text and variable, and the ledger keeps one line per call, whose
    `variable` names every variable asked, joined by `+`. `CodingRun.recipe` says which recipe
    ran.
  - `reliacode.coding.build_unit_prompt`, `UnitPrompt`, `unit_answer_schema` and
    `UNIT_PROMPT_VERSION` (1). The unit prompt hash covers the prompt, the templates, the
    schema and the rules' sentences and variables.
  - The default recipe is unchanged. Its prompts, prompt hashes and HTTP requests are pinned to
    what they were before this change, byte for byte, by `tests/test_default_prompts.py`.
  - `docs/backends.md` has a section with an example from start to finish.
- A backend for Anthropic's own Messages API, with prompt caching and Message Batches, and no new
  dependency:
  - `reliacode.AnthropicBackend(model, ...)` follows the same backend interface, so `code()` works
    with it unchanged, with both recipes. The key is read by its variable's name at call time and
    sent only in the `Authorization` header. The `anthropic-version` header is pinned to
    `2026-10-21` and recorded. No temperature is sent unless given. Overload, rate limits and
    server errors are tried again, honoring `retry-after` and `x-should-retry`.
  - `cache="5m"` or `"1h"` marks the system prompt, the part every call shares, for caching, never
    the text being coded. Caching changes no prompt text and no prompt hash. A warning is logged
    when the API shows that nothing was cached.
  - `thinking`, `effort` and `structured_output` are sent as given (`thinking`,
    `output_config.effort`, `output_config.format`) and recorded. Thinking tokens are counted
    from `output_tokens_details.thinking_tokens`. No thinking text reaches a result or a line.
  - `RequestParameters` gains `api_version`, `thinking`, `effort` and `cache`, and `Response`
    gains `cache_write_tokens`, `cache_write_1h_tokens`, `cache_read_tokens`, `batch_id` and
    `custom_id`, all at the end and `None` by default. `prompt_tokens` stays the whole input.
  - `reliacode.code_in_batches(...)` codes like `code()`, with the same records, through the
    Message Batches API, within its documented limits. Second asks go as a second round, and
    results are read by custom id. It returns a `reliacode.BatchRun` with the run, the batches
    (`BatchInfo`) and the requests that got no answer (`BatchFailure`).
  - A state file holds every batch id and the custom ids recorded, so a restart sends only what
    was never sent and adds no ledger line twice. Expired or failed requests are sent again only
    with `resubmit_failed=True`. After a lost answer to a batch's creation, nothing more is sent
    until `adopt_batch` or `resubmit_unconfirmed` says what happened.
  - Before a round of batches is sent, its worst case is printed and kept back from the budget,
    and given back as the results are recorded.
  - `ModelPrice` gains `cache_write_5m_per_million`, `cache_write_1h_per_million`,
    `cache_read_per_million`, `batch_discount`, `long_prompt_above` and `long_prompt_price`, so
    `summarize()` and the budget stay exact. Prices still come only from the caller.
  - The summary's `Totals` gains `cache_write_tokens` and `cache_read_tokens`, and its CSV the
    two columns at the end.
  - `OpenAICompatibleBackend` reads `prompt_tokens_details.cached_tokens` into
    `cache_read_tokens`. Its requests are unchanged, and without a cache-read price its costs are
    unchanged too.
  - `docs/backends.md` has a section with an example from start to finish for each path, and
    Anthropic's documentation quoted as read on 2026-11-25.
- Prevalence with prediction-powered inference (PPI++), with no new dependency:
  - `reliacode.variable_prevalence(codebook, codes, variable, gold=...)` and
    `reliacode.codebook_prevalence(codebook, codes, gold=...)` estimate the share of units with
    each code of a variable, nominal or ordinal. They use the model's codes on every unit and the
    gold codes on a random sample, both from `read_codes`. Each code gets the PPI++ estimate with
    a normal interval (95% by default), the classical estimate from the gold sample alone, the
    model-only share, the weight lambda and the effective number of gold units.
  - Lambda is tuned for each code and clipped to 0 to 1, with a note when it is clipped, or
    fixed with `model_weight=` (0 is the classical estimate, 1 plain PPI).
  - Gold samples can be simple or stratified (`strata=`, a mapping from unit to stratum). Each
    stratum's share is its share of the units with a model code, and one lambda serves all
    strata. A unit without a stratum is an error that names it.
  - With several gold coders, a unit's label is the share of them who gave the code, so two who
    differ give 0.5. One coder whose value is empty where the coders differ gives the agreed
    units only.
  - Units without a model code, sampled units without a gold value, and gold units without a
    model code are counted, left out and noted, with the assumption that they are missing at
    random. A figure that is not defined is `None` with a reason that names the stratum. Notes
    flag codes with fewer than 10 gold units that have them or lack them, clipped intervals,
    estimates outside 0 to 1, and intervals with no width.
  - The results (`VariablePrevalence`, `CodebookPrevalence`, `CategoryPrevalence`,
    `PrevalenceEstimate`, `Stratum`) record the method, the design and its strata, the weighting,
    the numbers of units, the confidence, the kind of interval, the codebook's content hash and
    the version, and give `table()`.
  - Checked against ppi_py 0.2.3 to within 1e-9, with reliacode's divisor of m - 1 pinned
    beside ppi_py's. Also checked against a two-stratum case worked out by hand, and by seeded
    simulations of coverage.
  - `docs/prevalence.md`: an example, the formulas and the derivation of lambda, the
    assumptions, how well the interval covers, and how to report it.
  - In a stratified design, a code gets a note that names each stratum that holds at least 10% of
    the population but has fewer than 5 gold units with the code, or without it. The interval may
    then cover less than its nominal level, even when the whole sample has many such units. Both
    limits were set from the simulations, and `docs/prevalence.md` has the table. No estimate or
    interval changes.
  - `gold_rule=` takes a line of text on how the gold values were settled, such as "agreed units
    only", and `VariablePrevalence.gold_rule` keeps it with the result (`None` by default).
  - `CategoryPrevalence.few_gold` records what the two notes on few gold units say, for code that
    reads the result: `"sample"`, `"stratum"`, both or neither. A result saved without it reads
    back as `None`. No estimate, interval or note changes.
- Methods text, with no new dependency:
  - `reliacode.methods_text(codebook, run=..., ledger=..., reliability=..., prevalence=...)` turns
    a study's records into up to three short paragraphs for a methods section and a supplement,
    both in Markdown and in LaTeX, with the same words. Every record is optional, but at least one
    is needed.
  - It computes nothing: every figure is a record's own figure, rounded for print by rules that
    never claim a bound that was not reached ("above 0.99", not 1.00). It claims nothing that no
    record holds, and it says what is missing, such as a cost without prices, a variable without
    agreement figures or a run that was not given.
  - The text names the codes whose prevalence intervals may cover less than their nominal level.
  - The supplement holds every setting, the whole hashes, the missing codes, kappa, each coder's
    shares of each code, each estimate beside the gold-only and model-only figures, the strata, the
    calls and cost of each model, every note and reason in full, the prompts and the references of
    the methods used.
  - The ids of units, requests and batches, the coded texts, the answers, the reasons for missing
    codes, paths and local addresses stay out of both. The names of coders and strata, the
    codebook's words, `gold_rule` and `extra_body` are printed as they are, and `prompts=False`
    leaves the prompts out.
  - A record made with another codebook is refused, and so is a ledger that also holds another
    run's calls. The message shows how to summarize only the right lines.
  - `reliacode.MethodsText` holds both texts in both formats, and `still_to_write` lists what only
    the author can say. `save()` writes them to `.md` or `.tex` files.
  - In LaTeX, long hashes, addresses, names and passages of code break across lines and do not run
    into the margin. In the tables, a coder's column grows with the coder's name, and LaTeX
    hyphenates a name that still does not fit. The prompts are printed as they were typed, with
    even spaces and straight apostrophes, which needs a LaTeX from 2020 or later. A new job in the
    checks compiles the document of `docs/methods.md` on every pull request.
  - No sentence of the text starts with a figure: "Six models", or "In all, 12 models".
  - `docs/methods.md`: an example, what each record adds, how figures are rounded, what to read
    before publishing, a minimal LaTeX document, and tables of what the text covers of the GUIDE-LLM
    checklist (Feuerriegel et al., 2026) and of Lombard, Snyder-Duch and Bracken (2002).
- Documentation site at <https://obadakraishan.github.io/reliacode/>, built from `docs/` with Sphinx:
  - A quickstart, from an empty folder to a methods text, with a small model on your own computer.
  - A reference of every public name, written from the docstrings. Every parameter and every field of
    a record now has a description there, and every function has an example with its output.
  - A page on privacy (where the texts go, and what the files keep) and one on citing reliacode.
  - The tests run the quickstart and the reference's examples. The site is built on every pull
    request, where a test makes sure that its pages load nothing from another host.
  - Building the site needs Python 3.13 and the new dependency group `docs`. Using reliacode needs
    neither.
- The first case study, on the tone of economic news. Nothing in the package changes with it:
  - A page on the site,
    <https://obadakraishan.github.io/reliacode/case-studies/economic-news.html>. A small model on one
    computer and a hosted one code 6,322 Dutch headlines that people coded before (van Atteveldt,
    van der Velden and Boukes, 2021; MIT License). The page has the steps with short code, the
    agreement with people, the share of each tone with and without PPI++, the cost and the time, and
    the methods text that `methods_text()` wrote.
  - `examples/economic-news/` with everything behind the page: the codebook, the set-up that was
    fixed before the first model call, a loader with a checksum for each file, the codes of the
    people and of the models by headline id, and the runs with their ledgers. No file holds a
    headline.
  - One command makes every figure again, without a model and without the internet:
    `uv run python examples/economic-news/figures.py`. Among them are the paper's own figures for
    crowd coders and students.
- `code()` goes on after a stop:
  - `state="run-state.jsonl"` keeps every finished answer in a file as soon as it is there. The same
    call with the same file asks only for what is missing. The result is that of a run without a
    stop, apart from the times. A finished file gives the run back without a call. Without `state`,
    nothing changes.
  - The file holds the ids of the texts, the codes, the model's raw answers and the records of the
    calls. It never holds a text or the key, but an answer can quote a text.
  - A file from another run is refused, and the message names what differs: the codebook, the texts
    or their ids, the variables, the recipe, the rules, the attempts, the prompt, or a setting of
    the backend that can change an answer.
  - A last line that a stop cut off is dropped, and its text is asked again. A broken line anywhere
    else is refused, with its number. So is a line whose codes are no longer those that its answers
    give, for example because the check of a rule has changed.
  - Only one program can use a state file at a time. A run stops when another one has written to its
    file.
  - With a state file, a `BackendError` or a `BudgetError` also says how many texts are finished,
    where their answers are, and that the same call goes on.
  - `code()` and `code_in_batches()` refuse each other's state files, which hold different things.
  - The guide on backends has a section on long runs, with what to know before one starts.
- The second case study, on personal attacks and aggression in Wikipedia's discussions. Nothing in
  the package changes with it:
  - A page on the site,
    <https://obadakraishan.github.io/reliacode/case-studies/personal-attacks.html>, for texts that
    must not go to a company. Two models on one computer code 6,000 comments that people coded before
    (Wulczyn, Thain and Dixon, 2017; CC0), and no comment leaves the computer. The page shows how to
    start a server for the study, how a long run goes on after a stop, the agreement with people and
    between the models, what the order of the levels adds, the share of attacks with and without
    PPI++, the time and the memory, and the methods text.
  - `examples/personal-attacks/` with everything behind the page. No file holds a comment or an id
    that leads to one: the codes of the people are counts, and the comments have numbers of our own.
  - One command makes every figure again, without a model, a comment or the internet:
    `uv run python examples/personal-attacks/figures.py`. Among them is the paper's own alpha for the
    attacks.
- The privacy guide says when texts must stay on your own computer, for example interviews and other
  data that people gave in confidence. It also says what that takes: a model that you have downloaded,
  an address of your own computer, a look at your proxy and at what a server leaves on the disk, and
  a try without a network.

### Changed
- **The ledger line format is now version 3** (`LEDGER_VERSION`): lines gain the cache counts,
  the batch ids and the four request settings, all at the end. Lines written with versions 1 and
  2 are still read, and a file can hold all three. A request in a batch has no latency of its
  own, so its line's `latency_seconds` is `None`.
- The credential-name guard on extra request fields now also refuses names containing auth,
  credential, bearer or cookie (so `author` too). A ledger line holding such a field name, which
  reliacode never wrote, can no longer be read.
- **The ledger line format is now version 2** (`LEDGER_VERSION`): lines gain `reasoning_tokens`
  and `parameters.extra_body`. Lines written with version 1 are still read, and a file can hold
  both. An older reliacode refuses version 2 lines with a message that says to update it.
- `code()` no longer writes any word of an unusable answer to the log: the INFO line names only
  the kind of problem, such as "the answer is not a JSON object". The answer stays in
  `CodingResult.answers` and in the missing reason, and the message sent to the model for its
  second try is unchanged.
- The example codebooks were revised after the author's review, so **both content hashes
  changed**:
  - `incivility.yaml`:
    - a new vulgarity example that is not also an aspersion
    - severity "mild" and "strong" definitions that put every accusation of lying on one level
    - a new severity rule: none if and only if `incivility_form` is none
    - new hash `sha256:0a56109f1da29f0242fae1edf057785de91e1f0d2474227e977764aaa2b234dd`
  - `news_frames.yaml`:
    - the responsibility wording now follows Semetko and Valkenburg's cause-or-solution framing
    - new hash `sha256:b4bdbacd8a7fae5da8725e4bd5c2f5f5a44187922e5ec380a2b21f2ee491bdb1`
  - Both files now record provenance `llm_drafted_human_validated`.
- The README's AI-use disclosure now describes the actual workflow: the author directs the work
  and reviews changes, and changes are not each reviewed before they are committed.
- The package description now matches the repository description.
- The README, the guides, the docstrings and one error message now name `granite4:3b` as the example
  of a model on your own computer.
- Two notes read better. The one on resamples with one code only is right for a single resample
  ("1 of the 2,000 resamples holds one code only"). The one on a large stratum gives the address of
  its part of the guide on the site, not the name of a file. No figure changes.
- The methods text gives both numbers when the shares of the codes are for fewer texts than the run
  coded: "among 6,038 of the 6,322 headlines the model coded". It said "among the 6,038 headlines",
  beside a first sentence with 6,322.
- The quickstart says how to paste a block into a terminal.
- Every Python example in the README and in the guides can be pasted into Python's own prompt. Four
  of them had no empty line after an indented part, which Python 3.12 and older need there.
- The checks on GitHub name each action by its commit, with the version beside it.
- What reliacode writes now survives a loss of power. It waits until the drive has each line of a
  ledger, each finished text in a state file of `code()`, and the state file of `code_in_batches()`,
  which says which batches were sent. A wait takes a few milliseconds. The files stay the same.
- A request to your own computer never goes through a proxy. Before, a proxy that was set on the
  computer got even the requests to `localhost`, with the texts in them. Both backends now go
  straight there, and `NO_PROXY` is not needed for it. Requests to any other address go through the
  proxy as before.
- The tests no longer copy the texts that you have downloaded for a case study. Before, each run
  left copies of them in your computer's folder for temporary files.
- `figures.py` of both case studies also works with a later version of reliacode than the one that
  wrote the texts in `results/`. A methods text names the version, so the script compares the texts
  without it and says so in one line. Any other difference is still an error.
- With Python 3.10 and pydantic 2.6 to 2.10, a mistake in a codebook ended in a `TypeError`. Now it
  gives the list of problems in plain words there too.
- `import reliacode` no longer prints four warnings with pydantic 2.6 to 2.9. They were about fields
  such as `model_requested`, and nothing was wrong.
- The checks on GitHub now cover Python 3.14 and 3.15 too, the lowest and the newest versions of the
  packages that reliacode needs, and Windows and macOS. The package says that it runs on any system.
- When the proxy of your computer refuses a request, the error says so in plain words, and whom to
  ask. Before, it was only `403 Forbidden`, as if the API key were refused. The new error gives the
  proxy's answer but never its address, which can hold a password. Its `reason` is `proxy_refused`.
  - A state file keeps the answers from before, as after any stop.
  - `code_in_batches()` no longer asks you to look for such a batch in the Claude Console, because
    Anthropic never got it.
- When the proxy of your computer could not reach the server (it answers with status 500 or more,
  such as 502, 503 or 504), the request is tried again, as often as `max_retries` says. Before, one
  such answer ended the run, while the same status from the server was tried again.
  - This holds for a batch too. No server got the request, so nothing is paid twice.
  - If the problem stays, the error says that the proxy could not reach the server, and to try again
    later. Its `reason` is `proxy_error`.
- The quickstart works on Windows as Windows is delivered. PowerShell can refuse the line that turns
  on the environment, so the page now starts in the Command Prompt. The checks on GitHub follow the
  page on Windows, macOS and Linux, with the built package.
- When the variable for an API key is not set, the error names the line that sets it on your system.
  On Windows it said `export`, which Windows does not know.
- On Windows, too, the last state file of `code_in_batches()` is there after a loss of power. Before,
  the one before it could come back, and then a batch would have been sent and paid for twice.
- The README's links are full addresses, so they also work on PyPI, which shows the README on a page
  of its own. A link to a guide leads to the site.
- A release on GitHub puts the package on PyPI. The workflow keeps no token. It installs and imports
  both packages first, refuses one with a `data/` folder, and waits for the maintainer's approval.
- The package calls itself an alpha version, no longer a pre-alpha: every part planned for version 0.1
  is there.

### Removed
- Removed internal development notes and the roadmap from the repository: `CLAUDE.md`,
  `docs/roadmap.md` and `docs/session-log.md` are no longer tracked and are now gitignored, as
  `prompts/` and `reports/` already were. The README no longer has an AI-use section or a
  roadmap link (it links the v0.1.0 milestone instead), and CONTRIBUTING no longer describes
  the maintainer's own AI use. The git history still contains the removed files.
