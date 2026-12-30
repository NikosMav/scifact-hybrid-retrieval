# Finding the right papers

The [chat](../README.md) reads three abstracts per claim, so the search has to put
the right papers near the top. This page compares ways to do that on the 300
claims of the BEIR SciFact test split. BM25 matches keywords, MiniLM compares
meaning, and hybrid combines the two rankings with reciprocal rank fusion.

<!-- SCIFACT_TEST_TABLE_START -->
| Method | nDCG@10 | Recall@100 | Reciprocal rank |
| --- | ---: | ---: | ---: |
| bm25 | 0.6762 | 0.9127 | 0.6456 |
| dense | 0.6451 | 0.9250 | 0.6110 |
| hybrid | 0.7194 | 0.9550 | 0.6869 |
<!-- SCIFACT_TEST_TABLE_END -->

Published reference points for BM25 are nDCG@10 0.665 (BEIR) and 0.6789 (Anserini).

## Limits

- These are the same 300 claims as the SciFact development set, which the
  [reading comparison](before-after.md) uses. The search was not chosen on
  unseen data.
- The settings differ. This benchmark returns 100 abstracts and combines up to
  1,500 from each ranking. The chat returns three and combines up to 100.
- The chat was only tested with the combined search. These scores do not show how
  much a better ranking changes the model's answers.

## What else was tried

A cross-encoder reranker over the top 50 made the hybrid ranking worse. A second
encoder (BGE) beat MiniLM on its own. Combined with BM25, it matched MiniLM on nDCG@10
(0.7189 against 0.7194) and found slightly more within the top 100.

<!-- SCIFACT_ABLATION_TABLE_START -->
| Method | nDCG@10 | Recall@100 | Reciprocal rank |
| --- | ---: | ---: | ---: |
| hybrid_rerank | 0.6903 | 0.9550 | 0.6652 |
| bge | 0.7127 | 0.9417 | 0.6866 |
| bge_hybrid | 0.7189 | 0.9650 | 0.6865 |
<!-- SCIFACT_ABLATION_TABLE_END -->

## Where combining fails

On the main comparison, 10 queries drop by at least 0.5 nDCG@10 versus BM25. Query 785 goes from 1.0 to 0.0 while Recall@100 stays 1 (reciprocal rank 1/18). The low-birth-weight claim is outside the top 10 and inside the top 100 for MiniLM and hybrid. Hybrid loses Recall@100 to BM25 on 0 queries and is worse than both parents on 0 test queries. The case notes also cover the methionine and vCJD queries. [Three ranking failures](../results/scifact_failures.md).

## A larger collection

On published rankings over 500,000 SciFact-Open abstracts, hybrid retrieval found a
judged paper in the top ten for 157 of 206 claims. BM25 reached 134, and MiniLM
alone also reached 157, with different successes. [Full results and timing](scifact-open.md).

## Reproduce

From the repository root:

```bash
python -m pip install -e ".[scifact]"
python scripts/run_scifact_eval.py --split train
python scripts/run_scifact_eval.py --split test
python scripts/run_scifact_ablations.py --split test
python scripts/update_search_tables.py
```
