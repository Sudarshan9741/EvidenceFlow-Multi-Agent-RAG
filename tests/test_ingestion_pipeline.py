from pathlib import Path

from rag_engine.config.settings import Settings
from rag_engine.ingestion import pipeline
from rag_engine.retrieval.bm25_store import load_bm25_index


def test_ingest_preserves_prior_bm25_documents_and_assigns_stable_chunk_refs(
    tmp_path: Path, monkeypatch
) -> None:
    index_path = tmp_path / "bm25.pkl"
    settings = Settings(
        retrieval_mode="hybrid",
        bm25_index_path=str(index_path),
        enable_ingest_dedup=True,
    )
    monkeypatch.setattr(pipeline, "index_documents", lambda _docs, _settings: None)
    monkeypatch.setattr(
        pipeline, "existing_content_hashes", lambda _settings, _hashes: set()
    )

    first = tmp_path / "first.txt"
    first.write_text("Dense vector retrieval finds relevant evidence.", encoding="utf-8")
    second = tmp_path / "second.txt"
    second.write_text("BM25 finds lexical matches in the corpus.", encoding="utf-8")

    pipeline.ingest_path(first, settings)
    pipeline.ingest_path(second, settings)

    index = load_bm25_index(index_path)
    assert index is not None
    assert len(index.documents) == 2
    assert {doc.metadata["source"] for doc in index.documents} == {
        "first.txt",
        "second.txt",
    }
    assert all(doc.metadata["document_id"] for doc in index.documents)
    assert all(doc.metadata["chunk_ref"] for doc in index.documents)
