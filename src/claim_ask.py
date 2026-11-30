"""Answer a two-clause question one clause at a time, from one quoted sentence.

The gate's three two-fact questions ended at 2/3 for a reason that is not retrieval:
both facts reach the prompt, and the model answers the question it *sees* rather than
the block it needs. Handed six blocks it reads a table row (78.1% for DPR, then 85.0%
with the row removed, then 86.5% invented); handed the single sentence that says
"78.4% vs. 59.1% for top-20 accuracy on Natural Questions" plus the FEVER block, the
same model answers correctly.

So this module does the small thing that probe proved: split the question, and for each
clause find the one sentence in the retrieved blocks that is closest to that clause and
carries a number, then ask the model about that sentence alone. The answer is the
concatenation of the clause answers, each tagged with the block its sentence came from.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

from . import config
from .citations import content_words
from .entailment import split_premise
from .generation import get_client
from .query_split import split_question
from .store import RetrievedChunk

NUMBER = re.compile(r"\d")
MIN_SENTENCE = 24

CLAIM_SYSTEM = (
    "You answer one sub-question about numbers, using the supplied passage only.\n"
    "Rules:\n"
    "1. Search the passage, including any table rows, for the number the sub-question asks for.\n"
    "2. If such a number exists, you must answer. Start with the number, then name the system\n"
    "   it belongs to and quote the sentence or row it came from. Two sentences maximum.\n"
    "3. Never swap the values of two systems; keep each number with its own label.\n"
    "4. Only if no number for this sub-question appears anywhere in the passage, answer:\n"
    "   not in the passage."
)


def evidence_sentence(clause: str, contexts: Sequence[RetrievedChunk]) -> Optional[tuple[RetrievedChunk, str, float]]:
    """The sentence of the retrieved blocks that best answers one clause.

    Overlap with the clause decides; carrying a number breaks near-ties, because a
    sub-question phrased "how much / what accuracy" is answered by the cell or the
    clause that prints one. A table row scores zero on overlap (its cells are numbers,
    not words), which is exactly why it can no longer win here after it won in the
    cross-encoder and in the block budget.
    """
    words = set(content_words(clause))
    best: Optional[tuple[RetrievedChunk, str, float]] = None
    for chunk in contexts:
        for sentence in split_premise(chunk.text):
            if len(sentence) < MIN_SENTENCE:
                continue
            overlap = (len(words & set(content_words(sentence))) / len(words)) if words else 0.0
            score = overlap + (0.2 if NUMBER.search(sentence) else 0.0)
            if best is None or score > best[2]:
                best = (chunk, sentence.strip(), score)
    return best


def evidence_block(clause: str, contexts: Sequence[RetrievedChunk]) -> Optional[tuple[RetrievedChunk, float]]:
    """The block, not the sentence, that best answers one clause.

    Sentence isolation loses here: the number and the sentence that names the systems
    are often neighbours (the prose says "Contriever can underperform BM25", the 50.0%
    sits in the table beside it), so a one-sentence prompt earns a correct refusal.
    A block is small enough to contain the pair and big enough not to ask the model to
    hold a whole paper.
    """
    words = set(content_words(clause))
    best: Optional[tuple[RetrievedChunk, float]] = None
    for chunk in contexts:
        overlap = (len(words & set(content_words(chunk.text))) / len(words)) if words else 0.0
        score = overlap + (0.2 if NUMBER.search(chunk.text) else 0.0)
        if best is None or score > best[1]:
            best = (chunk, score)
    return best


def _tag(answer: str, block: int) -> str:
    """Make sure every clause answer is citable, without rewriting what the model said."""
    if block == 0:
        return answer
    return answer if re.search(r"\[\d+\]", answer) else f"{answer} [{block}]"


def answer_clause(
    clause: str,
    block_number: int,
    passage: str,
    *,
    model: Optional[str] = None,
    max_tokens: int = 80,
) -> str:
    client = get_client()
    messages = [
        {"role": "system", "content": CLAIM_SYSTEM},
        {"role": "user", "content": f"Passage:\n{passage}\n\nSub-question: {clause}"},
    ]
    response = client.chat.completions.create(
        model=model or config.LLM_MODEL,
        messages=messages,
        temperature=0,
        max_tokens=max_tokens,
    )
    text = (response.choices[0].message.content or "").strip()
    return _tag(text, block_number)


def decomposed_answer(
    question: str,
    contexts: Sequence[RetrievedChunk],
    *,
    model: Optional[str] = None,
    scope: str = "full",
) -> tuple[str, dict]:
    """Answer each clause from its own evidence, then join the answers.

    ``scope="full"`` keeps every block and narrows only the question; that is the
    only variant that cannot lose the evidence, and the two narrower ones were
    measured and lost it: one sentence per clause made the model refuse both
    questions (13 s and 5 s for the two), one block per clause did the same because
    the number and the system it belongs to sat in different blocks.
    """
    clauses = split_question(question)
    parts: list[str] = []
    used: list[dict] = []
    labelled = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(contexts))
    for clause in clauses:
        if scope == "full":
            # No reduction at all: every block stays, only the question narrows.
            # That is what the numbers show is needed, because the subject of a
            # number and the number itself sat in different blocks in both failures.
            passage = labelled
            number = 0
            score = 1.0
        elif scope == "sentence":
            found_sentence = evidence_sentence(clause, contexts)
            if found_sentence is None:
                continue
            chunk, passage, score = found_sentence
            number = contexts.index(chunk) + 1
        else:
            found_block = evidence_block(clause, contexts)
            if found_block is None:
                continue
            chunk, score = found_block
            passage = chunk.text
            number = contexts.index(chunk) + 1
        parts.append(answer_clause(clause, number, passage, model=model))
        used.append({"clause": clause, "block": number, "scope": scope,
                     "passage": passage[:200], "score": round(score, 3)})
    return " ".join(parts), {"clauses": len(clauses), "evidence": used}
