"""Command line help. The commands themselves are tested with the retriever and the reader."""

from evidence_retrieval.cli import build_parser


def test_help_names_the_commands_and_the_limits():
    text = build_parser().format_help()
    assert "not a fact-checker" in text
    assert "evidence" in text and "read" in text and "evidence_retrieval.chat" in text
    text.encode("cp1252")  # older Windows consoles
