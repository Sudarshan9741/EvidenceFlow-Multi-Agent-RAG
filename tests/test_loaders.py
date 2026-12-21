from pathlib import Path

from rag_engine.ingestion.identifiers import stable_document_id
from rag_engine.ingestion.loaders import load_documents


def test_load_documents_uses_relative_source_and_stable_document_id(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    nested = source / "projects"
    nested.mkdir(parents=True)
    (nested / "resume.txt").write_text("EvidenceFlow uses dense retrieval.", encoding="utf-8")

    documents = load_documents(source)

    assert len(documents) == 1
    assert documents[0].metadata["source"] == "projects/resume.txt"
    assert documents[0].metadata["document_id"] == stable_document_id(
        "projects/resume.txt"
    )
