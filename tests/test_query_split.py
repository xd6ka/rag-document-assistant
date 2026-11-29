"""Tests for the clause splitter: it must fire on two asks and stay quiet otherwise.

The asymmetry matters: a missed split leaves the old failure (one intent averaged away),
but a false split spends the candidate budget on a question that never had a second
intent — and on a four-block prompt that is half the prompt.
"""

from __future__ import annotations

import pytest

from src.query_split import split_question


@pytest.mark.parametrize(
    "question",
    [
        "Two papers, two numbers: how close is RAG to state-of-the-art on FEVER, "
        "and what top-20 accuracy does DPR report on Natural Questions?",
        "By how much does Contriever underperform BM25 on TREC-Covid in HyDE, "
        "and how large is the accuracy disparity between the best and worst position "
        "reported for the 13B model?",
        "What does the cross-encoder add over the dense stage, and how much does depth "
        "cost per question?",
    ],
)
def test_two_asks_are_split(question):
    clauses = split_question(question)
    assert len(clauses) == 2
    assert all(len(clause) >= 20 for clause in clauses)
    assert clauses[0].endswith("?") is False


@pytest.mark.parametrize(
    "question",
    [
        # A conjunction inside a list, not a second ask.
        "How do chunking and overlap interact?",
        # A second noun phrase with no question word: one ask, one answer.
        "In GraphRAG's comparison, what comprehensiveness win rate do intermediate-level "
        "summaries reach on Podcast, and low-level community summaries on News?",
        # A single-clause question that merely contains a comma.
        "On this corpus, what does stage-1 recall look like at 16 candidates?",
        # Long enough to split, but the second part continues the sentence.
        "A metric with a band per question, and a tolerance that is defensible on a labelled set "
        "is the whole point of the gate.",
    ],
)
def test_one_ask_is_left_whole(question):
    assert split_question(question) == [" ".join(question.split())]


def test_trailing_separator_does_not_leave_an_empty_clause():
    clauses = split_question("What is hit@4, and what is hit@1?")
    assert len(clauses) == 2
    assert "?" not in clauses[0]


def test_whitespace_is_normalised_before_splitting():
    clauses = split_question("What is  hit@4,\n and   what is hit@1?")
    assert clauses == ["What is hit@4", "what is hit@1"]
