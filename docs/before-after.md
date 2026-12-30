# Before and after reading: how the comparison works

One small model judges the same claim twice. First it sees only the claim. Then it also sees three abstracts found by this repository's hybrid search. Both verdicts are compared with the label SciFact's expert annotators gave.

## Result

| | Before | After |
| --- | ---: | ---: |
| Matches the expert label, of 188 | 87 (46%) | 142 (76%) |

Always answering "supported" scores 124 (66%). The gain is 29 percentage points before rounding, with a 95% interval of 21 to 37. Reading fixed 66 answers and broke 11.

| Expert label | Condition | Correct | Wrong | Cannot tell |
| --- | --- | ---: | ---: | ---: |
| Supported | before | 45 | 42 | 37 |
| Supported | after | 86 | 17 | 21 |
| Contradicted | before | 42 | 8 | 14 |
| Contradicted | after | 56 | 3 | 5 |

- **Memory often declines to answer.** Of its 101 misses, 51 were "cannot tell" and 50 were wrong verdicts. After reading, 26 were "cannot tell" and 20 were wrong.
- **Search matters.** The three abstracts included a paper with expert-marked evidence for 167 claims, and 130 of those verdicts were correct. For the other 21, 12 were correct.
- **Right verdict, right sentence.** 118 of the 142 correct answers quoted at least one sentence the experts marked.
- **Right sentence, wrong verdict.** 14 of the 20 wrong verdicts quoted a sentence the experts marked. A real, relevant quote does not make the answer right. We added this count after the run.
- **Badly formatted citations.** In 8 of the 188 answers, one sentence number had stray characters and was dropped. All 8 pointed to real sentences.
- **The other 112 claims.** The model still gave a verdict on 38 of them.

[Saved answers and metrics](../results/before_after/). They cover the development claims. The prompt trials and the repeat check described below were not saved in this repository.

The rules below were committed before the 188 development claims were run.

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

**What happened during the run.** It was interrupted three times, twice because the laptop ran low on memory and once at a planned time limit. It continued from the saved answers each time, so up to three unsaved requests were sent again. After the memory problem, two server memory options were added: `--load-mode none --cache-ram 0`. The first 45 answers were made without them. As a check, 63 answers were generated again with the final options. All 63 verdicts were the same, though the wording often differed. The published answers are the original ones.

## How the prompt was chosen

Prompts were tried on 40 training claims with annotated evidence that share no paper with the development claims. Version 1 did not ask for JSON in words, and 34 of 40 replies after reading were unusable. Version 2 added that one line to both conditions and scored 17/40 before and 31/40 after. Some of its memory answers complained that no studies were provided, which made memory look worse than it is. Version 3 tells the model plainly to use its own knowledge. It scored 18/40 and 30/40. We kept version 3 because it is the fairer comparison, although its gain is smaller. These are tuning numbers, not results.

## What this does not show

- **Truth.** The labels say whether particular abstracts support a claim. This is not a fact-checker.
- **Performance on new claims.** The claims and labels have been public since 2020, so the model may have seen them. This repository also used the development claims in earlier search experiments.
- **Quality of explanations.** Only verdicts and cited sentences are scored. Follow-up answers are not.
- **That a quote proves the verdict.** Code checks that every quoted sentence exists. Whether it is one the experts marked is counted separately.
