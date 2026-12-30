# Dataset directory

Nothing here is committed except this file.

## SciFact

```bash
python scripts/download_scifact.py data/scifact
```

This downloads the abstracts and claims that the chat and the evidence reader
use. The chat also saves its embeddings there. The document-ranking benchmark
loads its own copy (`beir/scifact`) through `ir_datasets`.

## ISOT news demo

Place `True.csv` and `Fake.csv` here (ISOT Fake News Dataset).

```bash
python scripts/download_data.py
```

The demo saves its index in `retrieval_index/`. If you delete it, run
`python -m evidence_retrieval build` again.
