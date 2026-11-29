"""Clause retrieval: each ask is retrieved and reranked against itself, then they share
the prompt in turn.

The property under test is not "more blocks" but *attribution*: the cross-encoder must
see clause 2 when scoring clause 2's candidates. The measured version of this is in the
gate repo — querying one clause at a time moved the missing page from 23rd to 3rd — and
re-ranking everything against the joint question silently undid it.
"""

from __future__ import annotations

import src.config as config
from src.store import RetrievedChunk

TWO_ASK = ("Two papers, two numbers: how close is RAG to state-of-the-art on FEVER, "
           "and what top-20 accuracy does BM25 reach on Natural Questions?")


class QuotaStore:
    """Fake store: per-document best-n. Document ``a`` dominates the global query."""

    def __init__(self):
        self.pools = {
            "a.pdf": [RetrievedChunk(text=f"a{page}", source="a.pdf", page=page, score=0.9 - page / 100,
                                     embedding=[1.0, float(page)]) for page in range(1, 6)],
            "b.pdf": [RetrievedChunk(text=f"b{page}", source="b.pdf", page=page, score=0.4 - page / 100,
                                     embedding=[0.0, 1.0]) for page in range(1, 3)],
        }

    def query(self, embedding, n_results, sources=None):
        return self.pools["a.pdf"][:n_results]

    def query_per_source(self, embedding, per_source, sources=None):
        return [c for group in self.pools.values() for c in group[:per_source]]

    def sources(self):
        return list(self.pools)


def test_each_clause_is_reranked_against_itself(monkeypatch):
    import src.retrieval as retrieval

    seen = []

    def fake_rerank(question, candidates, model_name=None):
        seen.append(question)
        return candidates

    monkeypatch.setattr(retrieval, "rerank_candidates", fake_rerank)
    retriever = retrieval.Retriever(QuotaStore())
    retriever.retrieve(TWO_ASK, k=4, split=True, cross_encoder=True, source_quota=2)
    assert len(seen) == 2
    assert seen[0].startswith("Two papers, two numbers: how close is RAG")
    assert seen[1].startswith("what top-20 accuracy does BM25")
    assert "and what top-20" not in seen[0]


def test_blocks_are_interleaved_and_counted_per_clause(monkeypatch):
    from src import config as cfg
    import src.retrieval as retrieval

    # The fake store has to answer differently for each clause, otherwise the two
    # pools are identical and deduplication (correctly) collapses them.
    monkeypatch.setattr(retrieval, "embed_query",
                        lambda text, model_name=None: [1.0] if "RAG" in text else [0.0])

    class TwoPoolStore(QuotaStore):
        def query_per_source(self, embedding, per_source, sources=None):
            key = "a.pdf" if embedding[0] > 0.5 else "b.pdf"
            return self.pools[key][:per_source]

    monkeypatch.setattr(cfg, "CLAUSE_BLOCKS", 2)
    monkeypatch.setattr(retrieval, "rerank_candidates", lambda q, c, model_name=None: c)
    retriever = retrieval.Retriever(TwoPoolStore())
    out = retriever.retrieve(TWO_ASK, k=4, split=True, cross_encoder=True, source_quota=2)
    assert len(out) == 4                      # two asks × two blocks
    assert retriever.last_stages["split"] is True
    # rank 1 of each clause comes before rank 2 of either: the second fact is not
    # pushed to the end of a prompt that the first fact filled.
    assert [chunk.source for chunk in out] == ["a.pdf", "b.pdf", "a.pdf", "b.pdf"]


def test_a_single_ask_path_is_untouched(monkeypatch):
    import src.retrieval as retrieval

    monkeypatch.setattr(retrieval, "rerank_candidates", lambda q, c, model_name=None: c)
    retriever = retrieval.Retriever(QuotaStore())
    out = retriever.retrieve("How do chunking and overlap interact?", k=2, split=True,
                             cross_encoder=True, source_quota=2)
    assert retriever.last_stages["split"] is False
    assert len(out) == 2
    assert all(chunk.source == "a.pdf" for chunk in out)  # global path, not per-document


def test_split_default_comes_from_config(monkeypatch):
    import src.retrieval as retrieval
    import src.query_split

    monkeypatch.setattr(config, "QUERY_SPLIT", True)
    monkeypatch.setattr(retrieval, "rerank_candidates", lambda q, c, model_name=None: c)
    retriever = retrieval.Retriever(QuotaStore())
    retriever.retrieve(TWO_ASK, k=4, cross_encoder=False, source_quota=2)
    assert retriever.last_stages["split"] is True
    assert len(src.query_split.split_question(TWO_ASK)) == 2
