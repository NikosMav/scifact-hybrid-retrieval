# Results

| Where | What | Methods |
| --- | --- | --- |
| [`before_after/`](before_after/) | Answers from memory and after reading, with scores | [Before and after reading](../docs/before-after.md) |
| `scifact_*` files in this folder | Search methods compared on SciFact | [Finding the right papers](../docs/search.md) |
| [`scifact_open/`](scifact_open/) | Search over 500,000 abstracts | [SciFact-Open](../docs/scifact-open.md) |
| [`reader/`](reader/) | Evidence reader | [Reader](../docs/reader.md) |
| [`rationales/`](rationales/) and `selector_comparison.csv` | Sentence selection | [Sentence selection](../docs/sentence-selection.md) |

Do not edit these files by hand. Each methods page lists the commands that rebuild them.

## SciFact search files

| File | Contents |
| --- | --- |
| `scifact_test_metrics.csv` | BM25, MiniLM and hybrid on `beir/scifact/test` |
| `scifact_test_per_query.csv` | Scores per claim for that run |
| `scifact_test_ablations.csv` | Cross-encoder reranking and `bge-small-en-v1.5` |
| `scifact_train_metrics.csv` | The same comparison on `beir/scifact/train` |
| `scifact_train_per_query.csv` | Scores per claim for the train split |
| `scifact_failures.md` | Three misses from the test run |
| `scifact_eval_meta.json` | Tokenizer, reference points, sign tests and commands |
