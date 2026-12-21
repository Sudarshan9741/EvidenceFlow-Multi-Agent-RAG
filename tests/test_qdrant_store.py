from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models


class _FixedEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


def test_qdrant_round_trip_preserves_citation_metadata() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="citation-metadata",
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.COSINE,
        ),
    )
    store = QdrantVectorStore(
        client=client,
        collection_name="citation-metadata",
        embedding=_FixedEmbeddings(),
    )
    store.add_documents(
        [
            Document(
                page_content="Dense retrieval and BM25 support hybrid search.",
                metadata={
                    "source": "resume.pdf",
                    "page": 0,
                    "chunk_id": 3,
                    "document_id": "document-1",
                    "chunk_ref": "chunk-1",
                },
            )
        ],
        ids=["00000000-0000-0000-0000-000000000001"],
    )

    result = store.similarity_search("hybrid search", k=1)[0]

    assert result.metadata["source"] == "resume.pdf"
    assert result.metadata["page"] == 0
    assert result.metadata["chunk_id"] == 3
    assert result.metadata["document_id"] == "document-1"
    assert result.metadata["chunk_ref"] == "chunk-1"
