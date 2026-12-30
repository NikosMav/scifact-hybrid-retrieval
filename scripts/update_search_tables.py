#!/usr/bin/env python3
"""Copy the SciFact metric CSVs into the tables of docs/search.md."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "search.md"
SCIFACT = ROOT / "results" / "scifact_test_metrics.csv"
SCIFACT_ABLATION = ROOT / "results" / "scifact_test_ablations.csv"
SCIFACT_START = "<!-- SCIFACT_TEST_TABLE_START -->"
SCIFACT_END = "<!-- SCIFACT_TEST_TABLE_END -->"
SCIFACT_ABLATION_START = "<!-- SCIFACT_ABLATION_TABLE_START -->"
SCIFACT_ABLATION_END = "<!-- SCIFACT_ABLATION_TABLE_END -->"


def fmt(x: float) -> str:
    return f"{x:.4f}"


def build_scifact_table(df: pd.DataFrame) -> str:
    cols = [
        ("method", "Method", None),
        ("ndcg@10", "nDCG@10", fmt),
        ("recall@100", "Recall@100", fmt),
        ("recip_rank", "Reciprocal rank", fmt),
    ]
    header = "| " + " | ".join(c[1] for c in cols) + " |"
    sep = "| " + " | ".join("---" if c[2] is None else "---:" for c in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for key, _, formatter in cols:
            val = row[key]
            cells.append(str(val) if formatter is None else formatter(float(val)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _replace_block(text: str, start: str, end: str, body: str) -> str:
    if start not in text or end not in text:
        raise SystemExit(f"docs/search.md is missing markers {start} / {end}")
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + "\n" + body + "\n" + end + after


def main() -> int:
    text = PAGE.read_text(encoding="utf-8")
    text = _replace_block(text, SCIFACT_START, SCIFACT_END, build_scifact_table(pd.read_csv(SCIFACT)))
    text = _replace_block(text, SCIFACT_ABLATION_START, SCIFACT_ABLATION_END,
                          build_scifact_table(pd.read_csv(SCIFACT_ABLATION)))
    PAGE.write_text(text, encoding="utf-8", newline="\n")
    print(f"Updated the tables in {PAGE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
