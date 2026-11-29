"""Split a question into its separate asks.

A two-part question embedded as one vector averages two intents, and both retrieval
stages answer the average: on a corpus of eight papers, a question about two of them
got four blocks from the one it resembled most, and the second paper never appeared.
The measurement that motivates this module is in the sibling gate repo — the page
carrying the missing number sat 11th and 23rd inside its own paper by embedding
similarity, but 5th and 3rd when the question was queried one clause at a time.

The splitter is deliberately conservative: it cuts only where the second part opens
with a word that *asks something* (a wh-word or an auxiliary). "chunking and overlap"
and "low-level summaries on News" stay whole, because a false split costs a candidate
budget on a question that never had two intents.
"""

from __future__ import annotations

import re

# Words that open a second ask. A clause after a conjunction that starts with one of
# these is a new question; anything else is usually the continuation of a noun phrase.
_ASK_OPENERS = (
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "does", "do", "did", "is", "are", "was", "were", "can", "could", "should", "would", "will",
)

# Separators that can carry two asks, longest first so ", and " wins over " and ".
_SEPARATORS = ("; ", ", and ", ", whereas ", ", while ", " and ", " but ")

# 12 characters is below the shortest real clause this was built against ("what is hit@1"
# is 14) and above accidental fragments; the opener check is what keeps the split honest,
# this only stops "and overlap?" from becoming a query of its own.
_MIN_CLAUSE = 12

_TRAILING = " \t,;?"
_LEADING = " \t,;"


def _opens_an_ask(text: str) -> bool:
    word = text.strip().split(" ", 1)[0].strip(",.?!;:\"'").lower()
    return word in _ASK_OPENERS


def split_question(question: str) -> list[str]:
    """``["the whole question"]`` when there is one ask, two clauses when there are two.

    More than two asks is not attempted: the candidate budget cannot hold three
    intents at four blocks, and a splitter that fires on every comma would spend it
    on fragments. The second separator is ignored on purpose.
    """
    text = re.sub(r"\s+", " ", question).strip()
    if len(text) < 2 * _MIN_CLAUSE:
        return [text]

    for separator in _SEPARATORS:
        index = text.find(separator)
        while index != -1:
            head = text[:index].strip(_LEADING + _TRAILING)
            tail = text[index + len(separator):].strip(_LEADING + _TRAILING)
            if len(head) >= _MIN_CLAUSE and len(tail) >= _MIN_CLAUSE and _opens_an_ask(tail):
                return [head, tail]
            index = text.find(separator, index + 1)
    return [text]
