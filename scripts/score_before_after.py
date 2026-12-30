#!/usr/bin/env python3
"""Rebuild every before/after number from the saved answers. No model needed."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evidence_retrieval.eval.rationales import records

LABELS = {"SUPPORT": "supported", "CONTRADICT": "contradicted"}


def expert_verdict(claim):
    labels = {g["label"] for groups in claim["evidence"].values() for g in groups}
    if len(labels) != 1:
        raise ValueError(f"Claim {claim['id']} has labels {labels}")
    return LABELS[labels.pop()]


def paper_groups(claims):
    """Number claims so that any two sharing an evidence paper get the same number."""
    owner, parent = {}, list(range(len(claims)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, claim in enumerate(claims):
        for doc in claim["evidence"]:
            parent[root(i)] = root(owner.setdefault(doc, i))
    return np.array([root(i) for i in range(len(claims))])


def interval(change, groups, resamples=10_000, seed=0):
    """95% bootstrap interval of the mean change, resampling whole paper groups."""
    ids = np.unique(groups)
    totals = np.array([change[groups == g].sum() for g in ids])
    sizes = np.array([(groups == g).sum() for g in ids])
    picks = np.random.default_rng(seed).integers(0, len(ids), (resamples, len(ids)))
    means = totals[picks].sum(1) / sizes[picks].sum(1)
    return [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])]


def outcomes(verdicts, gold):
    kinds = Counter("correct" if v == g else "wrong" if v in LABELS.values() else "cannot_tell_or_invalid"
                    for v, g in zip(verdicts, gold))
    return {k: kinds[k] for k in ("correct", "wrong", "cannot_tell_or_invalid")}


def score(claims, rows):
    if len({(r.get("prompt"), r.get("model")) for r in rows}) > 1:
        raise ValueError("Answers come from more than one prompt or model.")
    answers = {}
    for row in rows:
        key = (row["claim_id"], row["condition"])
        if key in answers:
            raise ValueError(f"Duplicate answer {key}")
        answers[key] = row
    labelled = [c for c in claims if c["evidence"]]
    unlabelled = [c for c in claims if not c["evidence"]]
    gold = [expert_verdict(c) for c in labelled]
    before = [answers[c["id"], "before"]["verdict"] for c in labelled]
    after_rows = [answers[c["id"], "after"] for c in labelled]
    after = [r["verdict"] for r in after_rows]
    was, now = (np.array([v == g for v, g in zip(vs, gold)]) for vs in (before, after))
    groups = paper_groups(labelled)
    found = np.array([bool(set(r["doc_ids"]) & set(c["evidence"]))
                      for c, r in zip(labelled, after_rows)])
    on_evidence = [any(s in g["sentences"] for d, s in r["cited"] for g in c["evidence"].get(d, []))
                   for c, r in zip(labelled, after_rows)]
    n = len(labelled)
    result = {
        "claims": n, "paper_groups": len(set(groups.tolist())),
        "always_supported": gold.count("supported"),
        "before_correct": int(was.sum()), "after_correct": int(now.sum()),
        "change": round(float((now.sum() - was.sum()) / n), 4),
        "change_95": interval(now.astype(int) - was.astype(int), groups),
        "fixed": int((~was & now).sum()), "broken": int((was & ~now).sum()),
        "evidence_paper_in_top3": int(found.sum()),
        "after_correct_when_found": int(now[found].sum()),
        "after_correct_when_missed": int(now[~found].sum()),
        "after_correct_citing_expert_sentence": int((now & np.array(on_evidence)).sum()),
        "after_wrong_citing_expert_sentence": sum(
            v in LABELS.values() and v != g and e for v, g, e in zip(after, gold, on_evidence)),
        "answers_with_rejected_ids": sum(bool(r["rejected_ids"]) for r in after_rows),
        "invalid": {"before": before.count("invalid"), "after": after.count("invalid")},
        "outcomes": {label: {name: outcomes([v for v, g in zip(vs, gold) if g == label],
                                            [g for g in gold if g == label])
                             for name, vs in (("before", before), ("after", after))}
                     for label in LABELS.values()},
    }
    if unlabelled:
        given = [answers[c["id"], "after"]["verdict"] for c in unlabelled]
        result["no_annotated_evidence"] = {
            "claims": len(unlabelled), "still_gave_a_verdict": sum(v in LABELS.values() for v in given)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["tune", "dev"], default="dev")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = records(args.answers)
    claims = records(args.data / f"claims_{'dev' if args.split == 'dev' else 'train'}.jsonl")
    if args.split == "tune":
        seen = {r["claim_id"] for r in rows}
        claims = [c for c in claims if c["id"] in seen]
    text = json.dumps(score(claims, rows), indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
