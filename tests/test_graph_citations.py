from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException

from rag_engine.agents import graph as graph_module
from rag_engine.config.settings import Settings


def _document(
    text: str,
    *,
    source: str,
    score: float,
    chunk_id: int,
    chunk_ref: str,
) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "page": 0,
            "page_label": "1",
            "score": score,
            "chunk_id": chunk_id,
            "document_id": "document-1",
            "content_hash": f"hash-{chunk_id}",
            "chunk_ref": chunk_ref,
        },
    )


def _initial_state() -> dict:
    return {
        "question": "How does EvidenceFlow retrieve evidence?",
        "original_question": "How does EvidenceFlow retrieve evidence?",
        "filters": {},
        "documents": [],
        "answer": "",
        "citations": [],
        "grounding_score": 0.0,
        "warnings": [],
        "iteration": 0,
        "status": "",
        "trace_id": "test-trace",
        "grounded_claim_rate": 1.0,
        "claim_grounding": [],
        "pipeline_trace": [],
    }


class _Retriever:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def invoke(self, _question: str) -> list[Document]:
        return self.documents


class _TextLLM:
    model = "test-model"

    def __init__(self, text: str) -> None:
        self.text = text

    def stream(self, _prompt: str):
        yield SimpleNamespace(content=self.text)


class _Router:
    def __init__(self, llm) -> None:
        self.llm = llm

    def for_question(self, _question: str, _context: str):
        return self.llm

    def for_structured(self):
        return self.llm


def _settings(**overrides) -> Settings:
    return Settings(
        retrieval_mode="dense",
        reranker_mode="keyword",
        top_k=2,
        enable_source_confidence=False,
        enable_feedback_loop=False,
        enforce_per_claim_citations=True,
        **overrides,
    )


def test_invalid_answer_validation_cannot_pass_critique_on_lexical_scores() -> None:
    state = {
        "grounding_score": 1.0,
        "grounded_claim_rate": 1.0,
        "iteration": 0,
        "answer_validation": {"required": True, "valid": False},
    }

    assert graph_module.route_after_critique(
        state, _settings()
    ) == "fallback"


@pytest.mark.asyncio
async def test_graph_attributes_answer_claims_to_reranked_context(monkeypatch) -> None:
    documents = [
        _document(
            "General notes without retrieval details.",
            source="notes.txt",
            score=0.9,
            chunk_id=0,
            chunk_ref="notes:0",
        ),
        _document(
            "EvidenceFlow uses dense vector retrieval and BM25. "
            "Reciprocal Rank Fusion combines the ranked results.",
            source="resume.pdf",
            score=0.1,
            chunk_id=3,
            chunk_ref="resume:3",
        ),
    ]
    answer = (
        "EvidenceFlow uses dense vector retrieval and BM25. "
        "Reciprocal Rank Fusion combines the ranked results."
    )
    monkeypatch.setattr(
        graph_module,
        "build_retriever",
        lambda _settings: _Retriever(documents),
    )
    monkeypatch.setattr(
        graph_module,
        "ModelRouter",
        lambda _settings: _Router(_TextLLM(answer)),
    )

    graph = graph_module.build_graph(_settings())
    result = await graph.ainvoke(_initial_state())

    assert result["status"] == "ok"
    assert result["documents"][0].metadata["chunk_ref"] == "resume:3"
    assert "[1]" in result["answer"]
    assert all(claim["is_grounded"] for claim in result["claim_grounding"])
    assert all(claim["valid_indices"] == [1] for claim in result["claim_grounding"])
    assert result["citations"][0]["source"] == "resume.pdf"
    assert result["citations"][0]["page"] == 1
    assert result["citations"][0]["chunk_ref"] == "resume:3"


@pytest.mark.asyncio
async def test_graph_extracts_project_stack_from_matching_source_and_keeps_critique(
    monkeypatch,
) -> None:
    documents = [
        _document(
            "EvidenceFlow Test Document. Qdrant stores vectors. "
            "LangGraph helps build workflows. Ollama runs local models.",
            source="EvidenceFlow Test Document.txt",
            score=0.9,
            chunk_id=0,
            chunk_ref="fixture:0",
        ),
        _document(
            "EvidenceFlow - Multi-Agent RAG Platform Python, LangGraph, FastAPI, "
            "Qdrant, Ollama, Docker",
            source="resume.pdf",
            score=0.1,
            chunk_id=2,
            chunk_ref="resume:2",
        ),
    ]

    class _UnexpectedRouter:
        def __init__(self, _settings) -> None:
            pass

        def for_question(self, _question: str, _context: str):
            raise AssertionError("Project stack intent should use evidence extraction")

        def for_structured(self):
            raise AssertionError("Project stack intent should use evidence extraction")

    monkeypatch.setattr(
        graph_module,
        "build_retriever",
        lambda _settings: _Retriever(documents),
    )
    monkeypatch.setattr(graph_module, "ModelRouter", _UnexpectedRouter)

    state = _initial_state()
    state["question"] = "What is the technology stack of the EvidenceFlow project?"
    state["original_question"] = state["question"]
    result = await graph_module.build_graph(_settings()).ainvoke(state)

    assert result["status"] == "ok"
    assert result["answer"] == (
        "EvidenceFlow technology stack: Python, LangGraph, FastAPI, Qdrant, "
        "Ollama, and Docker [1]."
    )
    assert result["answer_validation"]["valid"] is True
    assert result["answer_validation"]["method"] == "evidence_extraction"
    assert [citation["source"] for citation in result["citations"]] == [
        "resume.pdf"
    ]
    assert result["citations"][0]["chunk_ref"] == "resume:2"
    assert any(trace["node"] == "critique" for trace in result["pipeline_trace"])


@pytest.mark.asyncio
async def test_graph_refuses_unsupported_numeric_claim(monkeypatch) -> None:
    documents = [
        _document(
            "EvidenceFlow uses dense retrieval and BM25.",
            source="resume.pdf",
            score=0.9,
            chunk_id=1,
            chunk_ref="resume:1",
        )
    ]
    monkeypatch.setattr(
        graph_module,
        "build_retriever",
        lambda _settings: _Retriever(documents),
    )
    monkeypatch.setattr(
        graph_module,
        "ModelRouter",
        lambda _settings: _Router(_TextLLM("The project used a 3B model.")),
    )

    graph = graph_module.build_graph(_settings())
    result = await graph.ainvoke(_initial_state())

    assert result["status"] == "insufficient_evidence"
    assert result["citations"] == []
    assert "missing_citations" in result["warnings"]
    assert "low_per_claim_grounding" in result["warnings"]


@pytest.mark.asyncio
async def test_invalid_structured_output_falls_back_without_http_shaped_success(
    monkeypatch,
) -> None:
    class _InvalidStructuredLLM:
        model = "test-model"

        def with_structured_output(self, _schema, **_kwargs):
            return self

        def invoke(self, _prompt: str):
            raise OutputParserException("invalid claims schema")

    documents = [
        _document(
            "EvidenceFlow uses dense retrieval and BM25.",
            source="resume.pdf",
            score=0.9,
            chunk_id=1,
            chunk_ref="resume:1",
        )
    ]
    monkeypatch.setattr(
        graph_module,
        "build_retriever",
        lambda _settings: _Retriever(documents),
    )
    monkeypatch.setattr(
        graph_module,
        "ModelRouter",
        lambda _settings: _Router(_InvalidStructuredLLM()),
    )

    graph = graph_module.build_graph(_settings(structured_answers=True))
    result = await graph.ainvoke(_initial_state())

    assert result["status"] == "insufficient_evidence"
    assert result["citations"] == []
    assert "structured_output_invalid" in result["warnings"]


def test_context_and_citation_share_stable_identifiers(monkeypatch) -> None:
    doc = _document(
        "EvidenceFlow uses dense retrieval.",
        source="resume.pdf",
        score=0.8,
        chunk_id=3,
        chunk_ref="resume:3",
    )
    monkeypatch.setattr(
        graph_module,
        "count_tokens",
        lambda text, encoding_name: len(text),
    )

    context, included = graph_module._format_context(
        [
            doc,
            _document(
                "x" * 1300,
                source="other.txt",
                score=0,
                chunk_id=0,
                chunk_ref="other:0",
            ),
        ],
        Settings(max_context_tokens=1000),
    )
    citation = graph_module._citation(included[0], 1)

    assert len(included) == 1
    assert "[1] Source: resume.pdf" in context
    assert "Page: 1" in context
    assert "Chunk ID: resume:3" in context
    assert citation["id"] == 1
    assert citation["chunk_id"] == 3
    assert citation["chunk_ref"] == "resume:3"


def test_citation_preview_centers_the_evidence_used_by_the_answer() -> None:
    stack = (
        "EvidenceFlow - Multi-Agent RAG Platform Python, LangGraph, FastAPI, "
        "Qdrant, Ollama, Docker"
    )
    doc = _document(
        "Unrelated project details. " * 20 + stack,
        source="resume.pdf",
        score=0.8,
        chunk_id=2,
        chunk_ref="resume:2",
    )

    citation = graph_module._citation(
        doc,
        1,
        "EvidenceFlow technology stack: Python, LangGraph, FastAPI, Qdrant, "
        "Ollama, and Docker.",
    )

    preview = citation["content"]
    assert all(
        item in preview
        for item in ("EvidenceFlow", "Python", "FastAPI", "Qdrant", "Ollama", "Docker")
    )
    assert "Unrelated project details" not in preview
