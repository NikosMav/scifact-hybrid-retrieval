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


def text_of(content) -> str:
    """Gradio passes history content as text or as a list of typed parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or ""
    return "".join(text_of(part) for part in content or [])


def quote_lines(answer: dict) -> str:
    lines = [f"> {q['text']}\n>\n> *{q['title'].strip()}* [{q['id']}]" for q in answer["quotes"]]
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
        chatbot=gr.Chatbot(show_label=False, height=640),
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
    search = HybridSearch(records(args.data_dir / "corpus.jsonl"), cache_dir=args.data_dir)
    build(Assistant(search, args.base_url, args.model)).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
