"""Gradio chat: one conversation is one claim, answered before and after reading.

    python -m evidence_retrieval.chat --data-dir data/scifact
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

from evidence_retrieval.before_after import Assistant, HybridSearch, numbered
from evidence_retrieval.eval.rationales import records

LABEL = {"supported": "Supported", "contradicted": "Contradicted",
         "cannot_tell": "Cannot tell", "invalid": "No usable answer"}
FOLLOWUPS = ["Explain this simply", "What did these studies measure?"]
EXAMPLES = [
    "Exposure to fine particulate air pollution is associated with anxiety.",
    "Aspirin inhibits the production of PGE2.",
    "Antibiotic use in infants reduces the risk of childhood asthma.",
    "Vitamin D deficiency is unrelated to birth weight.",
]


FONTS = Path(__file__).resolve().parents[1] / "demo" / "fonts"
# The public page's look. The second message is always the answer from memory.
CSS = """
@font-face{font-family:'Source Serif 4';font-weight:200 900;src:url('/gradio_api/file=FONTS/source-serif-4-latin.woff2') format('woff2')}
@font-face{font-family:'Source Sans 3';font-weight:200 900;src:url('/gradio_api/file=FONTS/source-sans-3-latin.woff2') format('woff2')}
.gradio-container,.gradio-container *{--font:'Source Sans 3','Segoe UI',sans-serif}
.gradio-container{background:#fbfcf7!important;color:#132e28;font-family:var(--font)!important}
.gradio-container .main{max-width:860px;margin:auto}
.gradio-container .prose,.gradio-container .prose p{font-family:var(--font);font-size:17px;color:#455b52}
.gradio-container h1{font:400 clamp(32px,6vw,46px)/1.1 'Source Serif 4',Georgia,serif!important;letter-spacing:-.03em;text-align:left!important;color:#132e28!important;margin:12px 0 4px!important}
#claims{border:0;background:none}#claims .bubble-wrap{background:none}
#claims .message{border:0!important;box-shadow:none!important;padding:14px 18px!important}
#claims .message,#claims .message :where(:not(svg,svg *)){color:#132e28;font-family:var(--font);opacity:1}
#claims .message p,#claims .message li{font-size:17px;line-height:1.5}
#claims .user.message{background:#132e28!important}#claims .user.message *{color:#fff!important}#claims .message-wrap{padding-bottom:56px}
#claims .bot.message{background:#dfede2!important}
#claims :nth-child(2 of .message-row) .bot.message{background:#efe8d8!important}
#claims :nth-child(3 of .message-row) .bot.message{background:none!important;padding:0!important}
#claims blockquote{border:0;padding:0;margin:12px 0 0}#claims .message blockquote *{font-family:'Source Serif 4',Georgia,serif}
#claims .message a{color:#115c48!important;text-underline-offset:.2em}
.gradio-container textarea{background:#fff!important;border:1px solid #72857a!important;font-size:17px!important;color:#132e28!important}
.gradio-container textarea::placeholder{color:#5b6e66!important}
#claims .placeholder-content{justify-content:flex-start!important;padding-top:20px}#claims .placeholder-content .examples{margin:0}
#claims .example{border-color:#72857a!important;background:none!important}#claims .example:hover{background:#e8eee4!important}
#claims .example *{font-size:17px!important;color:#132e28!important}
""".replace("FONTS", FONTS.as_posix())


def text_of(content) -> str:
    """Gradio passes history content as text or as a list of typed parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or ""
    return "".join(text_of(part) for part in content or [])


def quote_lines(answer: dict) -> str:
    quotes, lines = answer["quotes"], []
    for i, q in enumerate(quotes):
        last = i + 1 == len(quotes) or quotes[i + 1]["title"] != q["title"]  # name each paper once
        lines.append(f"> {q['text']} [{q['id']}]" + (f"\n>\n> *{q['title'].strip()}*" if last else ""))
    if answer["rejected"]:
        lines.append(f"_{len(answer['rejected'])} citation(s) removed: not a valid sentence number._")
    return "\n\n".join(lines)


def respond(assess, ask, message: str, history: list[dict]):
    """Yield the growing list of assistant messages for one user turn."""
    said = [(m["role"], text_of(m["content"])) for m in history]
    asked = [text for role, text in said if role == "user"]
    if not message.strip():
        yield [{"role": "assistant", "content": "Type a scientific claim to start."}]
        return
    if not asked:
        shown = []
        for step in assess(message.strip()):
            shown.append(step)
            yield list(shown)
        return
    # The claim and abstracts are always resent. On top of that, the model sees the last
    # exchange: its two verdicts at first, then the latest follow-up.
    turn = max(i for i, (role, _) in enumerate(said) if role == "user")
    replies = [text for _, text in said[turn + 1:]]
    if len(asked) == 1:
        replies = [text for text in replies if text.startswith(("**From memory", "**After reading"))]
    last = (asked[-1], "\n\n".join(replies)) if replies else None
    answer = ask(asked[0].strip(), message.strip(), last)
    body = "I could not read the model's reply. Please ask again." if answer["answer"] == "invalid" else answer["answer"]
    yield [{"role": "assistant", "content": "\n\n".join(filter(None, [body, quote_lines(answer)]))}]


def session(assistant):
    """Bind one assistant. Repeated work on the same claim is cached."""
    search = lru_cache(maxsize=32)(assistant.search)

    def assess(claim):
        _, before = assistant.before(claim)
        yield {"role": "assistant",
               "content": f"**From memory: {LABEL[before['verdict']]}**\n\n{before['reason']}"}
        documents = search(claim)
        yield {"role": "assistant", "content": numbered(documents).replace("\n", "\n\n"),
               "metadata": {"title": f"I read {len(documents)} abstracts", "status": "done"}}
        _, after = assistant.after(claim, documents)
        moved = "Same answer." if after["verdict"] == before["verdict"] else "I changed my answer."
        yield {"role": "assistant", "options": [{"value": f} for f in FOLLOWUPS],
               "content": "\n\n".join(filter(None, [
                   f"**After reading: {LABEL[after['verdict']]}** · {moved}",
                   after["reason"], quote_lines(after)]))}

    def ask(claim, question, last):
        return assistant.ask(claim, search(claim), question, last)[1]

    return assess, ask


def build(assistant):
    import gradio as gr

    assess, ask = session(assistant)

    def reply(message, history):
        try:
            yield from respond(assess, ask, message, history)
        except Exception as error:  # shown in the chat, for example when the server is off
            raise gr.Error(f"The model did not answer: {error}") from error

    return gr.ChatInterface(
        reply, examples=EXAMPLES, title="Before and after reading",
        chatbot=gr.Chatbot(show_label=False, buttons=[], height="calc(100dvh - 310px)", elem_id="claims", group_consecutive_messages=False),
        textbox=gr.Textbox(placeholder="Enter a scientific claim", label="Scientific claim or question",
                           show_label=False, container=False, scale=7, submit_btn=True),
        description=("Give a scientific claim. A small AI model answers from memory, then again after reading "
                     "three abstracts. Ask follow-up questions, or clear the chat to try another claim.\n\n"
                     "Quotes are real sentences from the abstracts shown. That does not prove they support the answer."),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="Any OpenAI-compatible server.")
    parser.add_argument("--model", default="local")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    import gradio as gr

    gr.set_static_paths([FONTS])
    search = HybridSearch(records(args.data_dir / "corpus.jsonl"), cache_dir=args.data_dir)
    build(Assistant(search, args.base_url, args.model)).launch(
        server_name="127.0.0.1", server_port=args.port, css=CSS, footer_links=[],
        theme=gr.themes.Base(primary_hue="emerald", neutral_hue="stone", font=["Source Sans 3", "Segoe UI", "sans-serif"]))


if __name__ == "__main__":
    main()
