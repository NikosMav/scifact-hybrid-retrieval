"""Ask one model about a claim twice: from memory, then with abstracts in front of it.

LangChain is imported only when a model is built, so the search, parsing and
scoring helpers run without it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from evidence_retrieval.encoders import BM25Encoder, DenseEncoder
from evidence_retrieval.index import reciprocal_rank_fusion

TOP_K = 3
FUSION_DEPTH = 100
MAX_TOKENS = 256
VERDICTS = ("supported", "contradicted", "cannot_tell")
PROMPT_VERSION = "v3"

SYSTEM = """You assess one scientific claim.
Answer with one of three verdicts:
- supported: the claim is correct as stated.
- contradicted: the claim is wrong as stated, for example it gives the opposite direction or effect.
- cannot_tell: there is not enough to decide.
{source}
First give a reason of at most two short sentences, then the verdict."""

FROM_MEMORY = "Judge from your own scientific knowledge. No papers will be given, so do not mention them."
FROM_ABSTRACTS = "Judge from what the abstracts below report."
READING_NOTE = """
Then list the ids of the one to three sentences that best back the verdict, for example "2:7".
Leave the list empty if no sentence helps."""

FOLLOWUP = """You answer questions about a scientific claim and the abstracts provided.
Use only those abstracts. Answer in at most four short, plain sentences.
List the ids of the sentences you used, for example "2:7".
If the abstracts do not answer the question, say "These abstracts do not say." and leave the list empty."""


# Without this line the local model often returned nothing usable under the JSON schema.
JSON_LINE = "\nReply with one line of JSON: "


def answer_schema(*, cites: bool, followup: bool = False) -> dict:
    fields = {"answer": {"type": "string"}} if followup else {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
    }
    if cites:
        fields["sentence_ids"] = {
            "type": "array", "items": {"type": "string"}, "maxItems": 3}
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def numbered(documents: list[dict]) -> str:
    """Abstracts as the model sees them. Sentence ids are abstract:sentence, from 1."""
    blocks = []
    for d, doc in enumerate(documents, 1):
        lines = [f"Abstract {d}: {doc['title'].strip()}"]
        lines += [f"[{d}:{s}] {text.strip()}" for s, text in enumerate(doc["abstract"], 1)]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def claim_prompt(claim: str, documents: list[dict] | None = None) -> str:
    if documents is None:
        return f"Claim: {claim}"
    return f"{numbered(documents)}\n\nClaim: {claim}"


def cited(ids: list[str], documents: list[dict]) -> tuple[list[dict], list[str]]:
    """Split ids into real sentences, copied from the source, and ids that do not exist."""
    quotes, rejected = [], []
    for raw in ids:
        match = re.fullmatch(r"\[?(\d+):(\d+)\]?", str(raw).strip())
        d, s = (int(match[1]) - 1, int(match[2]) - 1) if match else (-1, -1)
        if 0 <= d < len(documents) and 0 <= s < len(documents[d]["abstract"]):
            quote = {"id": f"{d + 1}:{s + 1}", "doc_id": str(documents[d]["doc_id"]),
                     "title": documents[d]["title"], "sentence": s,
                     "text": documents[d]["abstract"][s].strip()}
            if quote not in quotes:
                quotes.append(quote)
        else:
            rejected.append(str(raw))
    return quotes, rejected


def parse(raw: str, documents: list[dict] | None = None, key: str = "verdict") -> dict:
    """Read a model reply. Anything malformed becomes verdict 'invalid', never a guess."""
    try:
        reply = json.loads(raw)
        value = reply[key]
        if not isinstance(value, str) or (key == "verdict" and value not in VERDICTS):
            raise ValueError(value)
        # A reply counts only if every requested field is there, in both conditions.
        if key == "verdict" and not isinstance(reply["reason"], str):
            raise ValueError(reply)
        ids = [] if documents is None else reply["sentence_ids"]
        if not isinstance(ids, list):
            raise ValueError(ids)
    except (ValueError, KeyError, TypeError, AttributeError):
        return {key: "invalid", "reason": "", "quotes": [], "rejected": []}
    quotes, rejected = cited(ids, documents or [])
    return {key: value, "reason": str(reply.get("reason", "")),
            "quotes": quotes, "rejected": rejected}


@dataclass
class HybridSearch:
    """The repository's BM25 + MiniLM search with reciprocal rank fusion."""

    documents: list[dict]
    encoder: object = field(default_factory=DenseEncoder)
    cache_dir: Path | None = None

    def __post_init__(self):
        passages = [" ".join([d["title"], *d["abstract"]]) for d in self.documents]
        self.bm25 = BM25Encoder().fit(passages)
        # Named after the exact texts in order, so another corpus never reuses these vectors.
        digest = hashlib.sha256(json.dumps(passages).encode()).hexdigest()[:16]
        cache = self.cache_dir and self.cache_dir / f"minilm-{digest}.npy"
        if cache and cache.exists():
            self.vectors = np.load(cache)
        else:
            self.vectors = self.encoder.encode(passages)
            if cache:
                np.save(cache, self.vectors)

    def __call__(self, claim: str, k: int = TOP_K) -> list[dict]:
        scores = self.vectors @ self.encoder.encode([claim])[0]
        dense = [(int(i), float(scores[i]))
                 for i in np.argsort(-scores, kind="stable")[:FUSION_DEPTH]]
        fused = reciprocal_rank_fusion([self.bm25.rank(claim, FUSION_DEPTH), dense], fetch=k)
        return [self.documents[i] for i, _ in fused]


class Assistant:
    """Three small LangChain pipelines that share one model."""

    def __init__(self, search, base_url="http://127.0.0.1:8080/v1", model="local", api_key="none"):
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI

        self.search = search
        llm = ChatOpenAI(base_url=base_url, model=model, api_key=api_key, temperature=0,
                         max_tokens=MAX_TOKENS, timeout=300, max_retries=0)

        def chain(system, schema):
            keys = {k: ["..."] if v["type"] == "array" else "..." for k, v in schema["properties"].items()}
            system += JSON_LINE + json.dumps(keys)
            prompt = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{user}")])
            fmt = {"type": "json_schema",
                   "json_schema": {"name": "answer", "strict": True, "schema": schema}}
            # extra_body skips the client's own parsing, which raises on a cut-off reply.
            # parse() above records such a reply as invalid instead.
            model = llm.bind(extra_body={"response_format": fmt})
            return prompt.partial(system=system) | model | StrOutputParser()

        self.memory = chain(SYSTEM.format(source=FROM_MEMORY), answer_schema(cites=False))
        self.reading = chain(SYSTEM.format(source=FROM_ABSTRACTS) + READING_NOTE,
                             answer_schema(cites=True))
        self.followup = chain(FOLLOWUP, answer_schema(cites=True, followup=True))

    def before(self, claim: str) -> tuple[str, dict]:
        raw = self.memory.invoke({"user": claim_prompt(claim)})
        return raw, parse(raw)

    def after(self, claim: str, documents: list[dict]) -> tuple[str, dict]:
        raw = self.reading.invoke({"user": claim_prompt(claim, documents)})
        return raw, parse(raw, documents)

    def ask(self, claim, documents, question, last=None) -> tuple[str, dict]:
        user = claim_prompt(claim, documents)
        if last:
            user += f"\n\nPrevious question: {last[0]}\nPrevious answer: {last[1]}"
        raw = self.followup.invoke({"user": f"{user}\n\nQuestion: {question}"})
        return raw, parse(raw, documents, key="answer")
