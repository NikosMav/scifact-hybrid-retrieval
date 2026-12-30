#!/usr/bin/env python3
"""Run claims through the before/after assistant and save every raw answer.

Finished answers are skipped, so an interrupted run continues where it stopped.
"""

import argparse
import json
import time
from pathlib import Path
from urllib.request import urlopen

from evidence_retrieval.before_after import PROMPT_VERSION, TOP_K, Assistant, HybridSearch
from evidence_retrieval.eval.rationales import records


def papers(claim):
    return {str(i) for i in claim["cited_doc_ids"]} | set(claim["evidence"])


def tuning_claims(train, dev, n):
    """Evidence-bearing training claims that share no paper with the dev split."""
    used = set().union(*(papers(c) for c in dev))
    free = [c for c in train if c["evidence"] and not papers(c) & used]
    step = len(free) / n
    return [free[int(i * step)] for i in range(n)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["tune", "dev"], default="tune")
    parser.add_argument("--limit", type=int, default=40, help="Number of tuning claims.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    args = parser.parse_args()

    corpus = records(args.data / "corpus.jsonl")
    dev = records(args.data / "claims_dev.jsonl")
    claims = dev
    if args.split == "tune":
        claims = tuning_claims(records(args.data / "claims_train.jsonl"), dev, args.limit)
    assistant = Assistant(HybridSearch(corpus, cache_dir=args.data), args.base_url)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{args.base_url}/models", timeout=10) as reply:
        run = {"prompt": PROMPT_VERSION, "model": Path(json.load(reply)["data"][0]["id"]).name}
    earlier = records(args.out) if args.out.exists() else []
    if any({k: r.get(k) for k in run} != run for r in earlier):
        raise SystemExit(f"{args.out} holds answers from another prompt or model. Use a new file.")
    done = {(r["claim_id"], r["condition"]) for r in earlier}
    with args.out.open("a", encoding="utf-8", newline="\n") as sink:
        for position, claim in enumerate(claims, 1):
            documents = assistant.search(claim["claim"])
            # Claims without annotated evidence have no expert verdict to compare with.
            for condition in ["before", "after"] if claim["evidence"] else ["after"]:
                if (claim["id"], condition) in done:
                    continue
                start = time.perf_counter()
                raw, answer = (assistant.before(claim["claim"]) if condition == "before"
                               else assistant.after(claim["claim"], documents))
                row = {"claim_id": claim["id"], "condition": condition, **run,
                       "verdict": answer["verdict"],
                       "seconds": round(time.perf_counter() - start, 2), "raw": raw}
                if condition == "after":
                    row |= {"doc_ids": [str(d["doc_id"]) for d in documents[:TOP_K]],
                            "cited": [[q["doc_id"], q["sentence"]] for q in answer["quotes"]],
                            "rejected_ids": answer["rejected"]}
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
            if position % 10 == 0:
                print(f"{position}/{len(claims)}", flush=True)


if __name__ == "__main__":
    main()
