from src.claim_ask import evidence_block, evidence_sentence
from src.store import RetrievedChunk


def chunk(text: str, source: str = "dpr-karpukhin-2020.pdf", page: int = 5) -> RetrievedChunk:
    return RetrievedChunk(text=text, source=source, page=page, score=0.5)


TABLE = chunk(
    "Gold 44.9 66.8 78.1 85.0\n"
    "Dist. Sup. 43.9 65.3 77.1 84.4\n"
    "Table 5: Retrieval accuracy on the development set of Natural Questions.",
    page=12,
)
PROSE = chunk(
    "DPR performs better than BM25 on all datasets.\n"
    "It reaches 78.4% vs. 59.1% for top-20 accuracy on Natural Questions, and 96.3% vs. 94.5% on FEVER.",
    page=5,
)

CLAUSE = "what top-20 accuracies do DPR and BM25 each reach on Natural Questions in the DPR paper"


def test_the_sentence_carrying_the_number_wins_over_a_table_row():
    found = evidence_sentence(CLAUSE, [TABLE, PROSE])
    assert found is not None
    _, sentence, _ = found
    assert "59.1%" in sentence
    assert "44.9" not in sentence


def test_evidence_returns_the_chunk_it_came_from():
    found = evidence_sentence(CLAUSE, [TABLE, PROSE])
    assert found is not None
    chunk_, _, _ = found
    assert chunk_.page == 5


def test_empty_context_returns_none():
    assert evidence_sentence(CLAUSE, []) is None
    assert evidence_block(CLAUSE, []) is None


def test_short_sentences_are_ignored():
    tiny = chunk("44.9 66.8.")
    assert evidence_sentence(CLAUSE, [tiny]) is None


def test_score_is_higher_for_the_clause_that_matches():
    found = evidence_sentence(CLAUSE, [TABLE, PROSE])
    assert found is not None
    assert found[2] > 0


def test_block_scope_keeps_the_number_and_its_subject_together():
    found = evidence_block(CLAUSE, [TABLE, PROSE])
    assert found is not None
    block, _ = found
    assert "59.1%" in block.text and "Natural Questions" in block.text
