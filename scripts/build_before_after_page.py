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
SITE = "https://nikosmav.github.io/scifact-hybrid-retrieval/"

STYLE = """
@font-face{font-family:'Source Serif 4';font-weight:200 900;font-display:swap;src:url(fonts/source-serif-4-latin.woff2) format('woff2')}
@font-face{font-family:'Source Sans 3';font-weight:200 900;font-display:swap;src:url(fonts/source-sans-3-latin.woff2) format('woff2')}
:root{color-scheme:light;--ink:#132e28;--soft:#455b52;--line:#c6d3ca;--teal:#115c48;--tan:#968052;--paper:#fbfcf7;--memory:#efe8d8;--reading:#dfede2;--serif:'Source Serif 4',Georgia,serif}
*{box-sizing:border-box}::selection{background:#c1dcc7}
body{margin:0;background:var(--paper);color:var(--ink);font:18px/1.5 'Source Sans 3','Segoe UI',sans-serif}
main,footer{max-width:780px;margin:auto;padding:0 20px}p{margin:0}
a{color:var(--teal);text-decoration-thickness:1px;text-underline-offset:.2em}a:hover{text-decoration-thickness:2px}
a:focus-visible,summary:focus-visible{outline:3px solid #916018;outline-offset:3px;border-radius:2px}
h1,h2{font-family:var(--serif);font-weight:400;line-height:1.05;text-wrap:balance;margin:0}
h1{font-size:clamp(40px,8vw,68px);letter-spacing:-.03em;padding-top:56px}h2{font-size:32px;letter-spacing:-.02em;margin:72px 0 8px}
.intro{font:400 23px/1.4 var(--serif);max-width:34em;margin:20px 0 14px;text-wrap:pretty}.intro b{font-weight:650}
.note{color:var(--soft);max-width:66ch;text-wrap:pretty}
.chart{margin:40px 0 20px}.row{display:grid;grid-template-columns:8.5em 1fr 3.6em;gap:0 16px;align-items:center;margin-bottom:18px}
.row span{line-height:1.25}.row small{display:block;color:var(--soft);font-size:15px}
.track{position:relative;height:40px;background:#edf0e7;box-shadow:inset 0 0 0 1px var(--line)}.track i{position:absolute;inset:0 auto 0 0;background:var(--tan)}.after .track i{background:var(--teal)}
.track::after{content:"";position:absolute;left:var(--base);top:-9px;bottom:-9px;border-left:2px dashed var(--ink)}.before .track::after{bottom:-20px}.after .track::after{border-color:#fff;top:0;bottom:0}
.after .track::before{content:"";position:absolute;left:var(--base);top:100%;height:12px;border-left:2px dashed var(--ink)}
.row b{font:600 30px/1 var(--serif);font-variant-numeric:lining-nums tabular-nums;text-align:right}
.base{display:grid;grid-template-columns:8.5em 1fr 3.6em;gap:0 16px;margin-top:-4px;color:var(--soft);font-size:16px;line-height:1.3}.base span{grid-column:2;width:var(--base);text-align:right;text-wrap:balance}
.tabs{display:flex;gap:8px;margin:22px 0 28px}.tabs a{flex:1 1 auto;display:flex;align-items:center;justify-content:center;min-height:44px;padding:6px 14px;border:1px solid #72857a;border-radius:6px;color:var(--ink);text-decoration:none;text-align:center;line-height:1.2}.tabs a:hover{background:#e8eee4}
.case{display:none;scroll-margin-top:110px}.case:target,body:not(:has(.case:target)) .case.first{display:block}
.msg{max-width:90%;padding:16px 20px 18px;border-radius:14px;margin:14px 0}.user{margin-left:auto;width:fit-content;background:var(--ink);color:#fff;font-size:19px;border-bottom-right-radius:3px}
.memory{background:var(--memory);border-bottom-left-radius:3px}.reading,.answer{background:var(--reading);border-bottom-left-radius:3px}
.head{display:flex;flex-wrap:wrap;justify-content:space-between;gap:2px 20px;margin-bottom:6px}.head strong{font-size:19px}
.mark{display:inline-flex;align-items:center;gap:6px;font-size:16px}.mark svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round}.miss{color:#8a3218}.match{color:var(--teal)}
summary{cursor:pointer;width:fit-content;padding:10px 0;color:var(--soft)}summary:hover{color:var(--teal)}.read ol{margin:0 0 8px;padding-left:22px}.read li{margin:4px 0}
blockquote{margin:14px 0 0;padding-left:18px;text-indent:-.42em;font:400 17px/1.45 var(--serif)}blockquote::before{content:"“"}blockquote::after{content:"”"}cite{display:block;margin-top:6px;padding-left:18px;font:400 15px/1.35 'Source Sans 3','Segoe UI',sans-serif}
.expert{margin:22px 0 14px;padding:16px 0;border:solid var(--ink);border-width:1px 0;text-wrap:pretty}.expert b{display:block;font:600 22px/1.25 var(--serif);margin-bottom:2px}
.follow summary{color:var(--teal);font-weight:600}
footer{margin-top:72px;padding-top:22px;padding-bottom:44px;color:var(--soft);font-size:16px}footer p+p{margin-top:10px}
@media(max-width:600px){body{font-size:17px}h1{padding-top:32px}h2{font-size:28px;margin-top:52px}.intro{font-size:20px;margin-top:14px}
.chart{margin-top:28px}.row{grid-template-columns:1fr auto;gap:6px 12px;margin-bottom:20px}.track{grid-area:2/1/3/3;height:32px}.before .track::after{top:-6px;bottom:-6px}.row small{display:inline;margin-left:8px}.base{display:block;margin-top:-6px}.base span{display:block}
.tabs{display:grid;grid-template-columns:1fr 1fr}.msg{max-width:96%;padding:14px 16px}}
"""

CHECK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2.5 8.5l3.5 3.5 7.5-8"/></svg>'
CROSS = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 3.5l9 9m0-9l-9 9"/></svg>'

# Keeps the page still when another example is chosen. Without it the links still work.
SCRIPT = """
const tabs=[...document.querySelectorAll('.tabs a')];
const mark=()=>tabs.forEach((t,i)=>t.hash===location.hash||(!i&&!tabs.some(x=>x.hash===location.hash))?t.setAttribute('aria-current','true'):t.removeAttribute('aria-current'));
tabs.forEach(t=>t.addEventListener('click',e=>{if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;e.preventDefault();const y=scrollY;location.replace(t.hash);scrollTo(0,y)}));
addEventListener('hashchange',mark);mark();
"""


def paper(doc):
    return (f'<a href="https://www.semanticscholar.org/paper/CorpusID:{doc["doc_id"]}">'
            f'{escape(doc["title"].strip())}</a>')


def quotes(answer):
    """Quoted sentences, naming each paper once after its last consecutive quote."""
    found, out = answer["quotes"], []
    for q, following in zip(found, [*found[1:], None]):
        last = following is None or following["doc_id"] != q["doc_id"]
        out.append(f'<blockquote>{escape(q["text"])}</blockquote>{f"<cite>{paper(q)}</cite>" if last else ""}')
    return "".join(out)


def message(kind, *parts):
    return f'<div class="msg {kind}">{"".join(parts)}</div>'


def heading(text, verdict, expert):
    """The verdict, and whether it matches the expert label when there is one."""
    mark = ""
    if expert:
        mark = (f'<span class="mark match">{CHECK}Matches the experts</span>' if verdict == expert
                else f'<span class="mark miss">{CROSS}Does not match</span>')
    return f'<p class="head"><strong>{text}: {LABEL[verdict]}</strong>{mark}</p>'


def case(item, claim, rows, corpus, first):
    before = parse(rows["before"]["raw"] if "before" in rows else item["before_raw"])
    documents = [corpus[i] for i in rows["after"]["doc_ids"]]
    after = parse(rows["after"]["raw"], documents)
    expert = expert_verdict(claim) if claim["evidence"] else None
    read = "".join(f"<li>{paper(d)}</li>" for d in documents)
    out = [
        f'<article class="case{" first" if first else ""}" id="claim-{claim["id"]}">',
        message("user", f'<p>{escape(claim["claim"])}</p>'),
        message("memory", heading("From memory", before["verdict"], expert), f'<p>{escape(before["reason"])}</p>'),
        f'<details class="read"><summary>Read {len(documents)} abstracts</summary><ol>{read}</ol></details>',
        message("reading", heading("After reading", after["verdict"], expert),
                f'<p>{escape(after["reason"])}</p>', quotes(after)),
        f'<p class="expert"><b>Expert label: {LABEL[expert] if expert else "no evidence marked"}</b>'
        f'{escape(item["note"])}</p>',
    ]
    if "followup" in item:
        turn = item["followup"]
        reply = parse(turn["raw"], documents, key="answer")
        out.append(f'<details class="follow"><summary>Follow-up: {escape(turn["question"])}</summary>'
                   + message("answer", f'<p>{escape(reply["answer"])}</p>', quotes(reply)) + "</details>")
    return "".join(out) + "</article>"


def bar(kind, name, count, total):
    share = 100 * count / total
    return (f'<div class="row {kind}"><span>{name}<small>{count} of {total}</small></span>'
            f'<div class="track"><i style="width:{share:.1f}%"></i></div><b>{share:.0f}%</b></div>')


def page(items, metrics, claims, answers, corpus):
    n = metrics["claims"]
    before, after, always = (round(100 * metrics[k] / n) for k in ("before_correct", "after_correct", "always_supported"))
    low, high = (f"{100 * x:.0f}" for x in metrics["change_95"])
    tabs = "".join(f'<a href="#claim-{i["claim_id"]}">{escape(i["tab"])}</a>' for i in items)
    cases = "".join(case(i, claims[i["claim_id"]], answers[i["claim_id"]], corpus, k == 0)
                    for k, i in enumerate(items))
    active = ",".join(["body:not(:has(.case:target)) .tabs a:first-child"]
                      + [f'body:has(#claim-{i["claim_id"]}:target) .tabs a[href="#claim-{i["claim_id"]}"]' for i in items])
    clear = low.startswith("-") or low == "0"
    change = (f"That is {metrics['after_correct'] - metrics['before_correct']} more correct answers, or "
              f"{100 * metrics['change']:+.0f} percentage points before rounding (95% interval {low} to {high})."
              + (" That is no clear improvement." if clear else ""))
    summary = (f"A small AI model judged {n} scientific claims. It matched the experts on {before}% from memory "
               f"and {after}% after reading research abstracts.")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Before and after reading</title><meta name="description" content="{summary}">
<link rel="canonical" href="{SITE}"><meta property="og:type" content="website"><meta property="og:url" content="{SITE}">
<meta property="og:title" content="Does a small AI model judge science better after reading it?"><meta property="og:description" content="{summary}">
<meta property="og:image" content="{SITE}social.png"><meta property="og:image:width" content="1280"><meta property="og:image:height" content="640">
<meta property="og:image:alt" content="Bar chart: {before}% from memory, {after}% after reading, {always}% for always answering supported"><meta name="twitter:card" content="summary_large_image">
<style>{STYLE}{active}{{background:var(--ink);border-color:var(--ink);color:#fff}}</style></head>
<body><main><h1>Before and after reading</h1>
<p class="intro">I gave a small AI model {n} scientific claims. It matched the experts on <b>{before}% from memory</b> and <b>{after}% after reading</b> research abstracts.</p>
<p class="note"><a href="{REPO}">Run the chat yourself</a> or see <a href="{REPO}/blob/main/docs/before-after.md">how the comparison works</a>.</p>
<div class="chart" style="--base:{100 * metrics["always_supported"] / n:.1f}%">{bar("before", "From memory", metrics["before_correct"], n)}{bar("after", "After reading", metrics["after_correct"], n)}
<div class="base"><span>Always answering “supported” would get {always}%</span></div></div>
<p class="note">{change} Reading fixed {metrics["fixed"]} answers and broke {metrics["broken"]}.</p>
<h2>Read the conversations</h2>
<p class="note">Recorded on my laptop. I chose these examples to show different outcomes, including failures. The score above covers all {n} claims with an expert label.</p>
<nav class="tabs" aria-label="Choose a conversation">{tabs}</nav>{cases}
</main><footer><p>Quotes are checked to be real sentences from the abstracts shown. That does not prove they support the answer. This is not a fact-checker.</p>
<p>Claims and labels: <a href="https://github.com/allenai/scifact">SciFact</a>, Wadden et al. 2020, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Abstracts: S2ORC, <a href="https://opendatacommons.org/licenses/by/1-0/">ODC-By 1.0</a>. Quoted text belongs to its authors. Claims keep the dataset’s original wording, typos included.</p>
<p>Earlier project: <a href="evidence-reader.html">evidence reader</a></p></footer><script>{SCRIPT}</script></body></html>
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
