# Privacy: what leaves your computer, and what the files keep

Texts for a content analysis are often about people, and some were given in confidence. This page
says where they go when a model codes them, when they must stay on your own computer, and what
reliacode's files keep of them.

## Where the texts go

Each request to a model holds one of your texts, the words of the codebook and the settings, but not
the id of the text. It goes to the address of your backend. If your computer uses a proxy, the
request goes through it, unless the address is your own computer. reliacode contacts no other
address, and reports its use to nobody. So it matters where the model runs:

- **On your own computer**, for example with Ollama: the texts stay there.
- **On a server of your university or group**, for example with vLLM: the texts go to that server.
  Ask who runs it, and whether it keeps the requests.
- **At a hosted service**: the texts go over the internet to a company, which handles them under its
  own terms.

One case is easy to miss. Ollama also offers models that run on its own servers, with names such as
`gpt-oss:120b-cloud`. You call them at the same local address, but the texts leave your computer.

## When the texts must stay on your own computer

Some texts may not go to a hosted service at all, however good its terms are. That is so when:

- **You promised it.** Interviews, diaries, private messages and open answers in a survey are the
  usual cases. If the consent form says that only the research team will see them, no service may.
- **Somebody else decided it.** An ethics board, a data management plan, or the archive or company
  that gave you the texts can forbid it. So can the law, for example for data on health.
- **It could hurt somebody if the texts got out.** It is often not enough to take out the names,
  because what people tell can give them away.

If you are not sure, ask your ethics board before the first request. A text that was sent cannot be
called back.

## How to keep them there

- **Use a model that you have downloaded,** and turn off the models on Ollama's own servers. For
  that, start Ollama with `OLLAMA_NO_CLOUD=1`. [Ollama's FAQ](https://docs.ollama.com/faq) has
  another way.
- **Give the backend an address of this computer.** It begins with `http://localhost` or
  `http://127.0.0.1`.
- **Look out for a proxy when you use other programs.** Some computers send every request through
  one, for example because a university has set it up. reliacode avoids it by itself: its requests
  to an address of this computer go straight there. Another program may not do that, and then the
  proxy gets your texts. So set `NO_PROXY=localhost,127.0.0.1` in the terminal before you start that
  program.
- **Know what stays on the disk.** [What the files keep](#what-the-files-keep) is about reliacode's
  own files. A server can keep something too. For models that run with Apple's MLX, [Ollama saves
  conversations](https://docs.ollama.com/faq#how-do-i-control-the-mlx-conversation-cache) on the
  disk, with your texts in them. While it runs, it deletes those that were not used for 24 hours.
  But with `OLLAMA_NOPRUNE=1`, as in the case study below, it skips this clean-up, and your texts
  can stay for much longer. If they must not stay on the disk, start Ollama with
  `OLLAMA_KV_CACHE_DISK_SIZE=0`. Then it saves no conversation.
- **Try it without a network.** Turn off the Wi-Fi and code a few invented texts. If that works, no
  step needs the internet.

The case study on [personal attacks and aggression](case-studies/personal-attacks.md) shows a whole
study done this way.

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
