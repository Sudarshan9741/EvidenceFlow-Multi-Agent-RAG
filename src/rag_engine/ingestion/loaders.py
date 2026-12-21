from pathlib import Path

from langchain_community.document_loaders import (
    CSVLoader,
    JSONLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from rag_engine.ingestion.identifiers import stable_document_id


def load_documents(source: Path) -> list[Document]:
    files = [source] if source.is_file() else [path for path in source.rglob("*") if path.is_file()]
    documents: list[Document] = []
    root = source if source.is_dir() else source.parent
    for file_path in files:
        if file_path.name.startswith("."):
            continue
        source_label = file_path.relative_to(root).as_posix()
        document_id = stable_document_id(source_label)
        for document in _load_file(file_path):
            documents.append(
                Document(
                    page_content=document.page_content,
                    metadata={
                        **document.metadata,
                        "source": source_label,
                        "document_id": document_id,
                    },
                )
            )
    return documents


def _load_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()
    if suffix == ".csv":
        return CSVLoader(str(path)).load()
    if suffix == ".json":
        return JSONLoader(str(path), jq_schema=".", text_content=False).load()
    if suffix in {".txt", ".md", ".rst"}:
        return TextLoader(str(path), encoding="utf-8").load()
    return []

