# Privacy: what leaves your computer, and what the files keep

Texts for a content analysis are often about people, and some were given in confidence. This page
says where they go when a model codes them, and what reliacode's files keep of them.

## Where the texts go

Each request to a model holds one of your texts, the words of the codebook and the settings, but not
the id of the text. It goes to the address of your backend. reliacode contacts no other address, and
reports its use to nobody. So it matters where the model runs:

- **On your own computer**, for example with Ollama: the texts stay there.
- **On a server of your university or group**, for example with vLLM: the texts go to that server.
  Ask who runs it, and whether it keeps the requests.
- **At a hosted service**: the texts go over the internet to a company, which handles them under its
  own terms.

One case is easy to miss. Ollama also offers models that run on its own servers, with names such as
`gpt-oss:120b-cloud`. You call them at the same local address, but the texts leave your computer.
[Ollama's FAQ](https://docs.ollama.com/faq) says how to turn these models off.

## Before you use a hosted service

- **May the texts leave?** Read your ethics approval, the consent forms, and the terms of the site
  or archive that the texts come from.
- **What does the service do with them?** Its terms should say how long it keeps requests, whether
  it trains models on them, who can read them, and in which countries. A free offer can have other
  terms than a paid one.
- **Can you send less?** Take out names, addresses and anything else that the coding does not need.
- **What will you tell your readers?** The methods text gives the address of the service. How you
  handled personal data is for you to add.

Your API key goes to that service only. reliacode reads it from an environment variable and writes
it to no file.

## What the files keep

- **The run**, saved with `run.model_dump_json()`, has the ids of your texts, the codes, the prompts
  and the model's answers. It does not have the texts, but an answer can quote one.
- **The ledger** has a hash and the length of each text. It has no text, no id of a text and no
  answer. Someone who guesses a short text can check the guess against its hash (see
  [what the file never holds](ledger.md#what-the-file-never-holds)).
- **The state file of a long run**, if you ask `code()` for one, has the ids of your texts, the codes
  and the model's answers. It does not have the texts, but an answer can quote one, so
  [keep it where you keep the run](backends.md#long-runs-going-on-after-a-stop).
- **The state file of a run in batches** has the ids of the batches and of their requests. It has no
  text, no id of a text and no answer.
- **The methods text and its supplement** have no text, no id of a text and no answer. They print
  the names of the coders and the words of the codebook, so
  [read both before you publish them](methods.md#what-to-read-before-you-publish).
