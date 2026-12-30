"""Before/after logic with synthetic abstracts. No model, LangChain or Gradio."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from evidence_retrieval.before_after import HybridSearch, cited, claim_prompt, parse
from tests.conftest import FakeDenseEncoder

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    {"doc_id": 11, "title": "Aspirin and headache", "abstract": ["We tested aspirin.", "Headache fell."]},
    {"doc_id": 22, "title": "Vitamin trial", "abstract": ["Vitamins had no effect."]},
]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_memory_prompt_contains_only_the_claim():
    assert claim_prompt("Aspirin works.") == "Claim: Aspirin works."
    reading = claim_prompt("Aspirin works.", DOCS)
    assert "[1:2] Headache fell." in reading and reading.endswith("Claim: Aspirin works.")


def test_only_real_sentences_can_be_quoted():
    quotes, rejected = cited(["1:2", "[2:1]", "1:2", "2:9", "0:1", "made up"], DOCS)
    assert [q["text"] for q in quotes] == ["Headache fell.", "Vitamins had no effect."]
    assert rejected == ["2:9", "0:1", "made up"]


@pytest.mark.parametrize("raw", ["", "{", "[]", "null", '{"verdict": "true"}', '{"verdict": ["supported"]}',
                                 '{"reason": "x"}', '{"verdict": "supported"}',
                                 '{"reason": "x", "verdict": "supported"}',
                                 '{"reason": "x", "verdict": "supported", "sentence_ids": "1:1"}'])
def test_malformed_replies_are_invalid(raw):
    assert parse(raw, DOCS)["verdict"] == "invalid"


def test_valid_reply_keeps_source_text():
    raw = json.dumps({"reason": "It fell.", "verdict": "supported", "sentence_ids": ["1:2"]})
    answer = parse(raw, DOCS)
    assert answer["verdict"] == "supported" and answer["quotes"][0]["doc_id"] == "11"


def test_search_returns_the_matching_paper():
    assert HybridSearch(DOCS, FakeDenseEncoder())("aspirin headache", k=1)[0]["doc_id"] == 11


def claim(i, label, doc):
    evidence = {doc: [{"sentences": [0], "label": label}]} if label else {}
    return {"id": i, "claim": str(i), "evidence": evidence, "cited_doc_ids": [int(doc)]}


def answer(i, condition, verdict, docs=(), cites=()):
    return {"claim_id": i, "condition": condition, "verdict": verdict,
            "doc_ids": list(docs), "cited": [list(c) for c in cites], "rejected_ids": []}


def test_score_counts_fixes_breaks_and_abstentions():
    claims = [claim(1, "SUPPORT", "7"), claim(2, "CONTRADICT", "7"), claim(3, "SUPPORT", "9"), claim(4, None, "9")]
    rows = [
        answer(1, "before", "cannot_tell"), answer(1, "after", "supported", ["7"], [("7", 0)]),
        answer(2, "before", "contradicted"), answer(2, "after", "supported", ["8"]),
        answer(3, "before", "invalid"), answer(3, "after", "supported", ["9"], [("9", 4)]),
        answer(4, "after", "contradicted", ["9"]),
    ]
    result = load("score_before_after").score(claims, rows)
    assert (result["before_correct"], result["after_correct"]) == (1, 2)
    assert (result["fixed"], result["broken"], result["paper_groups"]) == (2, 1, 2)
    assert (result["evidence_paper_in_top3"], result["after_correct_citing_expert_sentence"]) == (2, 1)
    assert result["outcomes"]["supported"]["before"] == {"correct": 0, "wrong": 0, "cannot_tell_or_invalid": 2}
    assert result["no_annotated_evidence"] == {"claims": 1, "still_gave_a_verdict": 1}


def test_wrong_verdicts_quoting_the_right_sentence_are_counted():
    rows = [answer(1, "before", "supported"), answer(1, "after", "contradicted", ["7"], [("7", 0)])]
    assert load("score_before_after").score([claim(1, "SUPPORT", "7")], rows)["after_wrong_citing_expert_sentence"] == 1


def test_missing_answers_are_not_ignored():
    with pytest.raises(KeyError):
        load("score_before_after").score([claim(1, "SUPPORT", "7")], [])


def test_answers_from_two_prompts_are_never_mixed():
    rows = [answer(1, "before", "supported") | {"prompt": "v1"}, answer(1, "after", "supported") | {"prompt": "v2"}]
    with pytest.raises(ValueError, match="more than one"):
        load("score_before_after").score([claim(1, "SUPPORT", "7")], rows)


def test_interval_resamples_groups_together():
    module = load("score_before_after")
    assert module.interval(np.array([1, 1, 1]), np.array([0, 1, 1])) == [1.0, 1.0]


def test_tuning_claims_share_no_paper_with_dev():
    train = [claim(1, "SUPPORT", "7"), claim(2, "SUPPORT", "8"), claim(3, None, "6")]
    picked = load("evaluate_before_after").tuning_claims(train, [claim(9, "SUPPORT", "7")], 1)
    assert [c["id"] for c in picked] == [2]


class FakeAssistant:
    def __init__(self):
        self.searches, self.asked = 0, []

    def search(self, text):
        self.searches += 1
        return DOCS

    def before(self, text):
        return "", parse('{"reason": "I recall so.", "verdict": "contradicted"}')

    def after(self, text, documents):
        return "", parse('{"reason": "It fell.", "verdict": "supported", "sentence_ids": ["1:2", "9:9"]}', documents)

    def ask(self, text, documents, question, last):
        self.asked.append((text, question, last))
        return "", parse('{"answer": "It tested aspirin.", "sentence_ids": ["1:1"]}', documents, key="answer")


def test_chat_answers_twice_then_follows_up_without_searching_again():
    from evidence_retrieval.chat import respond, session

    fake = FakeAssistant()
    assess, ask = session(fake)
    *_, first = respond(assess, ask, "Aspirin works.", [])
    assert [m["content"].split("\n")[0] for m in (first[0], first[2])] == [
        "**From memory: Contradicted**", "**After reading: Supported** · I changed my answer."]
    assert "> Headache fell." in first[2]["content"] and "1 citation(s) removed" in first[2]["content"]

    history = [{"role": "user", "content": [{"type": "text", "text": "Aspirin works."}]}, *first]
    *_, second = respond(assess, ask, "What did the study measure?", history)
    history += [{"role": "user", "content": "What did the study measure?"}, *second]
    list(respond(assess, ask, "Why?", history))
    assert fake.searches == 1
    text, question, (_, verdicts) = fake.asked[0]
    assert (text, question) == ("Aspirin works.", "What did the study measure?")
    assert "From memory: Contradicted" in verdicts and "After reading: Supported" in verdicts
    assert "[1:1]" not in verdicts  # the abstracts are sent once, not repeated here
    assert fake.asked[1][0] == "Aspirin works." and fake.asked[1][2][0] == "What did the study measure?"
