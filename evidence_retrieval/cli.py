"""Search SciFact from the command line, without a language model.

The chat is a separate program: python -m evidence_retrieval.chat
"""

from __future__ import annotations

import argparse
from pathlib import Path


def cmd_evidence(args):
    from evidence_retrieval.eval.rationales import EvidenceRetriever, records

    if not args.text.strip() or args.top_k < 1:
        raise SystemExit("Provide a nonempty claim and a positive --top-k.")
    retriever = EvidenceRetriever(records(args.data_dir / "corpus.jsonl"))
    selector = None
    if args.selector == "learned":
        selector = retriever.fit_selector(records(args.data_dir / "claims_train.jsonl"))
    for rank, hit in enumerate(retriever.retrieve(args.text, args.top_k, selector), 1):
        print(f"{rank}. {hit['title']} [SciFact {hit['doc_id']}]")
        if hit["sentence_id"] is not None:
            print(f"   Sentence {hit['sentence_id'] + 1}: {hit['sentence'].strip()}")
    return 0


def cmd_read(args):
    from evidence_retrieval.eval.rationales import EvidenceRetriever, records
    from evidence_retrieval.reader import Reader, candidates, first_sentence, select_budget

    if not args.text.strip():
        raise SystemExit("Provide a nonempty claim.")
    reader = Reader.load(args.model)
    retriever = EvidenceRetriever(records(args.data_dir / "corpus.jsonl"))
    scored = reader.score(candidates(retriever, args.text))
    if args.mode in ("selective", "first"):
        best = first_sentence(scored)
        if best is None or (args.mode == "selective" and not reader.accepts(best[2])):
            print("Abstained. No sentence cleared the calibrated cutoff.")
            return 0
        doc, position, _ = best
        selections = [(doc, [position])]
    else:
        selections = [(doc, select_budget(scores, args.budget, args.mode == "window"))
                      for doc, scores in scored]
    for doc, indices in selections:
        print(f"{doc['title']} [SciFact {doc['doc_id']}]")
        for i in indices:
            print(f"  Sentence {i + 1}: {doc['abstract'][i].strip()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evidence_retrieval",
        description="Find scientific evidence for a claim in SciFact. This is not a fact-checker.",
        epilog="To start the chat, run: python -m evidence_retrieval.chat --help",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    evidence = sub.add_parser("evidence", help="Search SciFact and select a sentence per abstract")
    evidence.add_argument("text", help="Scientific claim to search for")
    evidence.add_argument("--data-dir", type=Path, required=True, help="SciFact release directory")
    evidence.add_argument("--top-k", type=int, default=3, help="Number of abstracts to display")
    evidence.add_argument("--selector", choices=["tfidf", "learned"], default="tfidf")
    evidence.set_defaults(func=cmd_evidence)

    read = sub.add_parser("read", help="Show one calibrated SciFact sentence or inspect evidence sets")
    read.add_argument("text")
    read.add_argument("--data-dir", type=Path, required=True)
    read.add_argument("--model", type=Path, required=True, help="Frozen reader.json from evaluate_reader")
    read.add_argument("--mode", choices=["selective", "first", "ranked", "window"], default="selective")
    read.add_argument("--budget", type=int, choices=[1, 3], default=3,
                      help="Sentences per abstract in ranked or window mode")
    read.set_defaults(func=cmd_read)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
