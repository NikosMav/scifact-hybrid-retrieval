#!/usr/bin/env python3
"""Build demo/index.html from saved answers. No model needed.

results/before_after/conversations.json lists the chosen claims, why each was
chosen, and any recorded follow-up. Everything else comes from the saved run.
"""

import argparse
import json
from html import escape
from pathlib import Path

from evidence_retrieval.before_after import parse
from evidence_retrieval.chat import LABEL
from evidence_retrieval.eval.rationales import records
from score_before_after import expert_verdict

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "before_after"
REPO = "https://github.com/NikosMav/scifact-hybrid-retrieval"

STYLE = """
:root{color-scheme:light;--ink:#132e28;--soft:#455b52;--line:#c6d3ca;--teal:#115c48;--paper:#fbfcf7;--before:#ece7da;--after:#dfede2}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 'Source Sans 3','Segoe UI',Arial,sans-serif}
main,footer{max-width:800px;margin:auto;padding:0 20px}a{color:var(--teal);text-underline-offset:.2em}
h1,h2{font-family:'Source Serif 4',Georgia,serif;font-weight:400;letter-spacing:-.02em;line-height:1.1}
h1{font-size:clamp(36px,7vw,60px);margin:48px 0 14px}h2{font-size:28px;margin:52px 0 10px}
.intro{font-size:20px;color:var(--soft);max-width:60ch;margin:0 0 30px}
.score{margin:0;padding:0;list-style:none}.score li{display:grid;grid-template-columns:11.5em 1fr;gap:4px 14px;align-items:center;margin:10px 0}
.track{display:flex;align-items:center;gap:10px}.bar{height:26px;border-radius:0 4px 4px 0;background:#b9ab86}.now .bar{background:var(--teal)}.base .bar{background:none;border:1.5px dashed #84958c}
.track b{white-space:nowrap}.note{color:var(--soft);max-width:66ch}
.tabs{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}.tabs a{padding:7px 14px;border:1px solid #aebeb3;border-radius:4px;color:var(--ink);text-decoration:none}.tabs a:hover{background:#e2eae0}
.case{display:none}.case:target,body:not(:has(.case:target)) .case.first{display:block}
.msg{max-width:88%;padding:14px 18px;border-radius:14px;margin:12px 0}.msg p{margin:0 0 8px}.msg p:last-child{margin:0}
.user{margin-left:auto;width:fit-content;background:var(--teal);color:#fff;border-bottom-right-radius:3px}
.memory{background:var(--before);border-bottom-left-radius:3px}.reading,.answer{background:var(--after);border-bottom-left-radius:3px}
.verdict{font-weight:700}.read{margin:12px 0;color:var(--soft)}.read summary{cursor:pointer}.read ol{margin:8px 0;padding-left:22px}
blockquote{margin:10px 0 0;padding-left:12px;border-left:3px solid #8fb39f;font-size:16px}cite{display:block;font-size:14px;color:var(--soft)}
.expert{border-top:1px solid var(--line);margin-top:18px;padding-top:12px}footer{border-top:1px solid var(--line);margin-top:56px;padding-top:18px;padding-bottom:36px;color:var(--soft);font-size:15px}
a:focus-visible,summary:focus-visible{outline:3px solid #916018;outline-offset:3px}
@media(max-width:560px){.score li{grid-template-columns:1fr}.msg{max-width:100%}}
"""


def paper(doc):
    return (f'<a href="https://www.semanticscholar.org/paper/CorpusID:{doc["doc_id"]}">'
            f'{escape(doc["title"].strip())}</a>')


def quotes(answer):
    """Quoted sentences, naming each paper once after its last consecutive quote."""
    found, out = answer["quotes"], []
    for q, following in zip(found, [*found[1:], None]):
        last = following is None or following["doc_id"] != q["doc_id"]
        out.append(f'<blockquote>{escape(q["text"])}{f"<cite>{paper(q)}</cite>" if last else ""}</blockquote>')
    return "".join(out)


def message(kind, *parts):
    return f'<div class="msg {kind}">{"".join(parts)}</div>'


def case(item, claim, rows, corpus, first):
    before = parse(rows["before"]["raw"] if "before" in rows else item["before_raw"])
    documents = [corpus[i] for i in rows["after"]["doc_ids"]]
    after = parse(rows["after"]["raw"], documents)
    out = [f'<article class="case{" first" if first else ""}" id="claim-{claim["id"]}">',
           message("user", f'<p>{escape(claim["claim"])}</p>')]
    out.append(message("memory", f'<p class="verdict">From memory: {LABEL[before["verdict"]]}</p>',
                       f'<p>{escape(before["reason"])}</p>'))
    out.append(f'<details class="read"><summary>Read {len(documents)} abstracts</summary><ol>'
               + "".join(f"<li>{paper(d)}</li>" for d in documents) + "</ol></details>")
    out.append(message("reading", f'<p class="verdict">After reading: {LABEL[after["verdict"]]}</p>',
                       f'<p>{escape(after["reason"])}</p>', quotes(after)))
    if "followup" in item:
        turn = item["followup"]
        reply = parse(turn["raw"], documents, key="answer")
        out += [message("user", f'<p>{escape(turn["question"])}</p>'),
                message("answer", f'<p>{escape(reply["answer"])}</p>', quotes(reply))]
    label = LABEL[expert_verdict(claim)] if claim["evidence"] else "no evidence marked"
    out.append(f'<p class="expert"><b>Expert label: {label}.</b> {escape(item["note"])}</p></article>')
    return "".join(out)


def bar(kind, name, count, total):
    share = 100 * count / total
    return (f'<li class="{kind}"><span>{name}</span><span class="track"><span class="bar" style="width:{share * .68:.1f}%">'
            f'</span><b>{count} of {total} ({share:.0f}%)</b></span></li>')


def page(items, metrics, claims, answers, corpus):
    n = metrics["claims"]
    low, high = (f"{100 * x:.0f}" for x in metrics["change_95"])
    tabs = "".join(f'<a href="#claim-{i["claim_id"]}">{escape(i["tab"])}</a>' for i in items)
    cases = "".join(case(i, claims[i["claim_id"]], answers[i["claim_id"]], corpus, k == 0)
                    for k, i in enumerate(items))
    active = ",".join(['body:not(:has(.case:target)) .tabs a:first-child']
                      + [f'body:has(#claim-{i["claim_id"]}:target) .tabs a[href="#claim-{i["claim_id"]}"]' for i in items])
    clear = low.startswith("-") or low == "0"
    change = (f"The change is {100 * metrics['change']:+.0f} percentage points (95% interval {low} to {high})."
              + (" That is no clear improvement." if clear else ""))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Before and after reading</title><meta name="description" content="A small AI model judges scientific claims from memory, then after reading research abstracts. Both are scored against expert labels."><style>{STYLE}{active}{{background:var(--teal);border-color:var(--teal);color:#fff}}</style></head>
<body><main><h1>Before and after reading</h1>
<p class="intro">I gave a small AI model scientific claims twice: once from memory, once with research abstracts in front of it. Then I scored both against expert labels.</p>
<ul class="score">{bar("then", "From memory", metrics["before_correct"], n)}{bar("now", "After reading", metrics["after_correct"], n)}{bar("base", "Always “supported”", metrics["always_supported"], n)}</ul>
<p class="note">Agreement with the expert label. {change} Reading fixed {metrics["fixed"]} answers and broke {metrics["broken"]}.</p>
<h2>Read the conversations</h2>
<p class="note">Recorded on my laptop. I chose these examples to show different outcomes, including failures. The score above covers all {n} claims with an expert label.</p>
<nav class="tabs" aria-label="Choose a conversation">{tabs}</nav>{cases}
</main><footer><p><a href="{REPO}">Run the chat yourself</a> · <a href="{REPO}/blob/main/docs/before-after.md">How the comparison works</a> · <a href="evidence-reader.html">Earlier evidence reader</a></p>
<p>Quotes are checked to be real sentences from the abstracts shown. That does not prove they support the answer. This is not a fact-checker.</p>
<p>Claims and labels: <a href="https://github.com/allenai/scifact">SciFact</a>, Wadden et al. 2020, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Abstracts: S2ORC, <a href="https://opendatacommons.org/licenses/by/1-0/">ODC-By 1.0</a>. Quoted text belongs to its authors.</p></footer></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "index.html")
    args = parser.parse_args()
    answers = {}
    for row in records(RESULTS / "answers.jsonl"):
        answers.setdefault(row["claim_id"], {})[row["condition"]] = row
    html = page(json.loads((RESULTS / "conversations.json").read_text(encoding="utf-8")),
                json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8")),
                {c["id"]: c for c in records(args.data / "claims_dev.jsonl")}, answers,
                {str(d["doc_id"]): d for d in records(args.data / "corpus.jsonl")})
    args.out.write_text(html, encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
