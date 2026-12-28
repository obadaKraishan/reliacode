# reliacode

**Content analysis with language models, held to the standards of human coders.**

A language model can code a whole archive while people code a small part of it. But a model makes
mistakes, and often in the same direction. So a study with a model as a coder owes its readers what
a study with human coders owes them: a codebook, a test of how far the coders agree, and a report
that others can check.

reliacode is a Python package for such studies. It is for researchers who do quantitative content
analysis, in communication and in other fields, and who can run a short Python script. The work has
four steps:

1. **Codebook.** You write your variables, categories and decision rules in
   [a codebook file](codebook-format.md). The package checks it and says in plain words what to fix.
2. **Coding.** [A model codes your texts](backends.md), on your own computer or at a hosted service.
   Each answer is checked against the codebook, and [a ledger](ledger.md) counts the calls, the
   tokens and the cost.
3. **Checking.** People code a sample of the texts. You see
   [how far the model agrees with them](reliability.md), and [how common each code is](prevalence.md)
   once the model's errors are corrected.
4. **Reporting.** The package writes [a methods text and its supplement](methods.md) from its
   records: the model, the prompts, the settings and the figures. It also lists what only you can
   add.

The [Quickstart](quickstart.md) shows how the steps fit together, with a dozen invented comments.
The first case study, on the [tone of economic news](case-studies/economic-news.md), takes 6,322
real headlines through them, with a small model on one computer and a hosted one. The second one, on
[personal attacks and aggression](case-studies/personal-attacks.md), is for texts that must not go
to a company: two models code 6,000 real comments, and no comment leaves the computer.

**Status: version 0.1.0, the first release.** `pip install reliacode` installs it. Its functions can
still change before version 1.0, and the [changelog](../CHANGELOG.md) says how. The code is on
[GitHub](https://github.com/obadaKraishan/reliacode).

```{toctree}
:hidden:

Home <self>
Quickstart <quickstart>
```

```{toctree}
:hidden:
:caption: Guides

The codebook format <codebook-format>
Backends <backends>
The ledger <ledger>
Reliability <reliability>
Prevalence <prevalence>
Methods text <methods>
Privacy <privacy>
```

```{toctree}
:hidden:
:caption: Case studies

Tone of economic news <case-studies/economic-news>
Personal attacks and aggression <case-studies/personal-attacks>
```

```{toctree}
:hidden:
:caption: Reference

Overview <reference/index>
Codebooks <reference/codebooks>
Coding texts <reference/coding>
Backends <reference/backends>
Message Batches <reference/batches>
Ledger <reference/ledger>
Reliability <reference/reliability>
Prevalence <reference/prevalence>
Methods text <reference/methods>
```

```{toctree}
:hidden:
:caption: Project

Citing reliacode <citing>
Changelog <https://github.com/obadaKraishan/reliacode/blob/main/CHANGELOG.md>
Contributing <https://github.com/obadaKraishan/reliacode/blob/main/CONTRIBUTING.md>
Issues <https://github.com/obadaKraishan/reliacode/issues>
License <https://github.com/obadaKraishan/reliacode/blob/main/LICENSE>
```
