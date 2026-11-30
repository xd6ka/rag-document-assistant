from src.entailment import split_premise
from src.generation import keep_sentences


BLOCK = (
    "Gold 44.9 66.8 78.1 85.0 Dist. Sup. 43.9 65.3 77.1 84.4 "
    "DPR reaches a top-20 accuracy of 78.4% on Natural Questions, against 59.1% for BM25. "
    "The second example is one where BM25 does better."
)
QUESTION = "what top-20 accuracy does BM25 reach on Natural Questions"


def test_keeps_the_sentence_the_question_supports():
    kept = keep_sentences(BLOCK, QUESTION, 1)
    assert "59.1%" in kept
    assert "The second example" not in kept


def test_limit_counts_sentences():
    kept = keep_sentences(BLOCK, QUESTION, 2)
    assert len(split_premise(kept)) <= 2


def test_limit_zero_keeps_the_block():
    assert keep_sentences(BLOCK, QUESTION, 0) == BLOCK


def test_short_block_is_untouched():
    text = "One sentence only."
    assert keep_sentences(text, QUESTION, 3) == text


def test_kept_sentences_keep_their_order():
    kept = keep_sentences(BLOCK, QUESTION, 2)
    pieces = split_premise(kept)
    assert pieces == sorted(pieces, key=BLOCK.index)
