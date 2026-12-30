# Data

Nothing here is committed except this file.

```bash
python scripts/download_scifact.py data/scifact
```

This downloads the SciFact abstracts and claims that the chat and the evidence
reader use. The chat also saves its embeddings there. The search benchmark loads
its own copy (`beir/scifact`) through `ir_datasets`.
