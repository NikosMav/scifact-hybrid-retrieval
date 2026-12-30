"""Committed numbers say what they mean. No model download."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_docs_regenerate_the_test_split():
    """The SciFact script defaults to train. The test table needs --split test."""
    script = (ROOT / "scripts" / "run_scifact_eval.py").read_text(encoding="utf-8")
    assert 'default="train"' in script
    page = (ROOT / "docs" / "search.md").read_text(encoding="utf-8")
    assert "python scripts/run_scifact_eval.py --split test" in page


def test_readme_numbers_match_the_result_files():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")
    metrics = json.loads((ROOT / "results" / "before_after" / "metrics.json").read_text(encoding="utf-8"))
    for key in ("before_correct", "after_correct", "always_supported"):
        assert f"{metrics[key]} ({100 * metrics[key] / metrics['claims']:.0f}%)" in readme
    ndcg = pd.read_csv(ROOT / "results" / "scifact_test_metrics.csv").set_index("method")["ndcg@10"]
    rows = {"bm25": "Keywords (BM25)", "dense": "Meaning (MiniLM)", "hybrid": "Both combined"}
    for method, label in rows.items():
        assert f"| {label} | {ndcg[method]:.2f} |" in readme


def test_scifact_failure_note_matches_the_per_query_csv():
    """The three misses in docs/search.md are the failure note, and those nDCG figures match the CSV."""
    import re

    page = (ROOT / "docs" / "search.md").read_text(encoding="utf-8")
    note = (ROOT / "results" / "scifact_failures.md").read_text(encoding="utf-8")
    assert "results/scifact_failures.md" in page
    assert "methionine" in page and "methionine" in note
    assert "vCJD" in page and "vCJD" in note
    assert "low-birth-weight" in page and "low birth weight" in note.lower()

    frame = pd.read_csv(ROOT / "results" / "scifact_test_per_query.csv", dtype={"query_id": str})
    claims = re.findall(r"Claim `(\d+)`:", note)
    assert claims == ["238", "48", "13"]
    sections = re.split(r"\n### ", note)
    for query_id, section in zip(claims, sections[1:]):
        subset = frame[frame["query_id"] == query_id].set_index("method")
        for method in ("bm25", "dense", "hybrid"):
            match = re.search(rf"- {method} nDCG@10=([0-9.]+);", section)
            assert match is not None, f"missing {method} line for claim {query_id}"
            reported = float(match.group(1))
            actual = float(subset.loc[method, "ndcg@10"])
            assert abs(reported - actual) < 5e-4


def test_fusion_tail_matches_the_per_query_csv():
    """The page's fusion-tail counts are the committed test file, not a retelling."""
    frame = pd.read_csv(ROOT / "results" / "scifact_test_per_query.csv", dtype={"query_id": str})
    wide = frame.pivot(index="query_id", columns="method")
    ndcg = wide["ndcg@10"]
    recall = wide["recall@100"]
    reciprocal = wide["recip_rank"]
    drop = ndcg["hybrid"] - ndcg["bm25"]
    assert int((drop <= -0.5).sum()) == 10

    query = "785"
    assert float(ndcg.loc[query, "bm25"]) == 1.0
    assert float(ndcg.loc[query, "hybrid"]) == 0.0
    assert float(recall.loc[query, "hybrid"]) == 1.0
    assert abs(float(reciprocal.loc[query, "hybrid"]) - (1 / 18)) < 1e-12

    claim = "13"
    for method in ("dense", "hybrid"):
        assert float(ndcg.loc[claim, method]) == 0.0
        assert float(recall.loc[claim, method]) == 1.0
    assert int((recall["hybrid"] < recall["bm25"]).sum()) == 0
    worse_than_both = (ndcg["hybrid"] < ndcg["bm25"]) & (ndcg["hybrid"] < ndcg["dense"])
    assert int(worse_than_both.sum()) == 0

    ablations = pd.read_csv(ROOT / "results" / "scifact_test_ablations.csv").set_index("method")
    assert abs(float(ablations.loc["bge_hybrid", "recall@100"]) - 0.965) < 1e-12

    page = " ".join((ROOT / "docs" / "search.md").read_text(encoding="utf-8").split())
    assert "10 queries drop by at least 0.5 nDCG@10 versus BM25" in page
    assert "Query 785 goes from 1.0 to 0.0 while Recall@100 stays 1 (reciprocal rank 1/18)" in page
    assert "outside the top 10 and inside the top 100 for MiniLM and hybrid" in page
    assert "Hybrid loses Recall@100 to BM25 on 0 queries" in page
    assert "worse than both parents on 0 test queries" in page
    assert "| bge_hybrid | 0.7189 | 0.9650 |" in page
