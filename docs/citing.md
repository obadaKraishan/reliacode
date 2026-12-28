# Citing reliacode

Name the version that you used, so that readers can find the same code. Here it is 0.1.0:

> Kraishan, O. (2027). *reliacode: Validated LLM content analysis*
> (Version 0.1.0) [Computer software].
> https://github.com/obadaKraishan/reliacode

**DOI: open.** Zenodo gives one to the release on the day that it comes out. It then stands here and
in both entries, in the place of the address.

The same as a BibTeX entry, which reference managers can import:

```bibtex
@software{reliacode,
  author = {Kraishan, Obada},
  title = {reliacode: Validated {LLM} Content Analysis},
  year = {2027},
  version = {0.1.0},
  url = {https://github.com/obadaKraishan/reliacode},
}
```

`pip show reliacode` prints your version. The last sentence of a [methods text](methods.md) names it
too.

## If you used a development version

Between two releases, the number does not say which code you had. Name the commit as well. Here it is
`1761568`:

> Kraishan, O. (2026). *reliacode: Validated LLM content analysis*
> (Version 0.1.0.dev0, commit 1761568) [Computer software].
> https://github.com/obadaKraishan/reliacode

If you installed reliacode with Git, `pip freeze` prints the commit after the last `@`. Its first
seven characters are enough. If you installed the zip file, take the last commit in
[GitHub's list](https://github.com/obadaKraishan/reliacode/commits/main) from before you installed
it.

## Cite the methods too

The supplement that [`methods_text()`](methods.md) writes ends with the references for the figures
in your text, such as Krippendorff's alpha.
