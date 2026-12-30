# Before and after reading: how the comparison works

One small model judges the same claim twice. First it sees only the claim. Then it also sees three abstracts found by this repository's hybrid search. Both verdicts are compared with the label SciFact's expert annotators gave.

This page was committed before the 188 development claims were run.

## Fixed in advance

| Item | Setting |
| --- | --- |
| Claims | All 188 SciFact development claims with annotated evidence |
| Model | Qwen3-4B-Instruct-2507, Q4_K_M, from `unsloth/Qwen3-4B-Instruct-2507-GGUF`, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |
| Server | llama.cpp build b13815: `llama-server -c 4096 -ngl 99 --parallel 1` |
| Search | BM25 and MiniLM, fused by rank, top 3 abstracts |
| Generation | Temperature 0, at most 256 tokens |
| Prompts | Version 3 in `evidence_retrieval/before_after.py` |

Both conditions share the same task text and the same three verdicts: supported, contradicted, cannot tell. One line differs: the first tells the model to use its own knowledge, the second to use the abstracts. The second also asks for sentence ids.

**Headline.** The number of the 188 claims where the verdict equals the expert label, before and after. Always answering "supported" would score 124 (66%), so that figure is always shown beside it. "Cannot tell" and unreadable replies count as not correct in both conditions. A reply is unreadable if it is not valid JSON or a requested field is missing.

**Uncertainty.** A 95% paired bootstrap interval for the change, with 10,000 resamples and seed 0. Claims that share an evidence paper are resampled together. If the interval includes zero, the result is reported as no clear improvement.

**The other 112 claims.** SciFact marks no evidence for them in the papers its annotators checked. That does not make them unknowable: "Aspirin inhibits the production of PGE2" is one of them. They have no expert verdict to compare with, so only one count is reported: how often the model still gave a verdict after reading.

**One run.** The development claims are run once, without automatic retries, and the result is published whichever way it goes. Any rerun is disclosed here.

## How the prompt was chosen

Prompts were tried on 40 training claims with annotated evidence that share no paper with the development claims. Version 1 did not ask for JSON in words, and 34 of 40 replies after reading were unusable. Version 2 added that one line to both conditions and scored 17/40 before and 31/40 after. Some of its memory answers complained that no studies were provided, which made memory look worse than it is. Version 3 tells the model plainly to use its own knowledge. It scored 18/40 and 30/40. We kept version 3 because it is the fairer comparison, although its gain is smaller. These are tuning numbers, not results.

## What this does not show

- **Truth.** The labels say whether particular abstracts support a claim. This is not a fact-checker.
- **Performance on new claims.** The claims and labels have been public since 2020, so the model may have seen them. This repository also used the development claims in earlier search experiments.
- **Quality of explanations.** Only verdicts and cited sentences are scored. Follow-up answers are not.
- **That a quote proves the verdict.** Code checks that every quoted sentence exists. Whether it is one the experts marked is counted separately.
