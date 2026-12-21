import pytest
from langchain_core.documents import Document

from rag_engine.agents.answer_validation import (
    QuestionIntent,
    classify_question,
    extract_supported_answer,
    validate_items,
)


def _doc(
    text: str,
    *,
    source: str,
    chunk_id: int,
    document_id: str = "resume-id",
) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "document_id": document_id,
            "chunk_id": chunk_id,
            "chunk_ref": f"{document_id}:{chunk_id}",
            "page_label": "1",
        },
    )


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "What is the technology stack of the EvidenceFlow project?",
            QuestionIntent.TECHNOLOGY_STACK,
        ),
        (
            "What are the two retrieval methods used in hybrid search?",
            QuestionIntent.RETRIEVAL_METHODS,
        ),
        (
            "Describe the EvidenceFlow project architecture.",
            QuestionIntent.PROJECT_ARCHITECTURE,
        ),
        (
            "Which programming language was used in EvidenceFlow?",
            QuestionIntent.PROGRAMMING_LANGUAGE,
        ),
        (
            "What machine learning models were used in the AI-Driven CAN Threat Detection System?",
            QuestionIntent.MACHINE_LEARNING_MODELS,
        ),
    ],
)
def test_classifies_supported_question_intents(
    question: str, expected: QuestionIntent
) -> None:
    assert classify_question(question) is expected


def test_retrieval_methods_are_extracted_without_fusion_or_reranking() -> None:
    irrelevant = _doc(
        "EvidenceFlow Test Document. Qdrant stores vectors; LangGraph runs workflows.",
        source="EvidenceFlow Test Document.txt",
        chunk_id=0,
        document_id="fixture-id",
    )
    heading = _doc(
        "EvidenceFlow - Multi-Agent RAG Platform Python, LangGraph, FastAPI, "
        "Qdrant, Ollama, Docker",
        source="resume.pdf",
        chunk_id=2,
    )
    evidence = _doc(
        "Implemented hybrid search (dense vector retrieval and BM25 with "
        "Reciprocal Rank Fusion) and cross-encoder reranking.",
        source="resume.pdf",
        chunk_id=3,
    )

    answer = extract_supported_answer(
        "What are the two retrieval methods used in the hybrid search implementation of EvidenceFlow?",
        [irrelevant, heading, evidence],
    )

    assert answer is not None
    assert answer.intent is QuestionIntent.RETRIEVAL_METHODS
    assert answer.text == "Dense vector retrieval and BM25 keyword retrieval"
    assert answer.documents == [evidence]
    assert answer.validation.valid is True
    assert answer.validation.expected_items == (
        "Dense vector retrieval",
        "BM25 keyword retrieval",
    )


def test_technology_stack_uses_matching_project_heading_not_generic_doc() -> None:
    generic = _doc(
        "EvidenceFlow Test Document. Qdrant is a vector database. "
        "LangGraph helps build workflows. Ollama runs local models.",
        source="EvidenceFlow Test Document.txt",
        chunk_id=0,
        document_id="fixture-id",
    )
    project = _doc(
        "EvidenceFlow - Multi-Agent RAG Platform Python, LangGraph, FastAPI, "
        "Qdrant, Ollama, Docker\n"
        "• Developed a multi-agent RAG platform.",
        source="resume.pdf",
        chunk_id=2,
    )

    answer = extract_supported_answer(
        "What is the technology stack of the EvidenceFlow project?",
        [generic, project],
    )

    assert extract_supported_answer(
        "What is the technology stack of the EvidenceFlow project?",
        [generic],
    ) is None
    assert answer is not None
    assert answer.text == (
        "EvidenceFlow technology stack: Python, LangGraph, FastAPI, Qdrant, "
        "Ollama, and Docker."
    )
    assert answer.documents == [project]
    assert answer.validation.valid is True


def test_programming_language_is_extracted_from_the_project_stack() -> None:
    project = _doc(
        "EvidenceFlow - Multi-Agent RAG Platform Python, LangGraph, FastAPI, "
        "Qdrant, Ollama, Docker",
        source="resume.pdf",
        chunk_id=2,
    )

    answer = extract_supported_answer(
        "Which programming language was used in EvidenceFlow?",
        [project],
    )

    assert answer is not None
    assert answer.intent is QuestionIntent.PROGRAMMING_LANGUAGE
    assert answer.text == "EvidenceFlow uses Python."
    assert answer.validation.expected_items == ("Python",)
    assert answer.documents == [project]


def test_machine_learning_models_come_from_named_project_evidence() -> None:
    evidence = _doc(
        "AI-Driven CAN Threat Detection System - Team of 4 Python, FastAPI\n"
        "The ML models (Random Forest, SVM,\n"
        "Isolation Forest) detect CAN threats.",
        source="resume.pdf",
        chunk_id=2,
    )

    answer = extract_supported_answer(
        "What machine learning models were used in the AI-Driven CAN Threat Detection System?",
        [evidence],
    )

    assert answer is not None
    assert answer.text == "Random Forest, SVM, and Isolation Forest"
    assert answer.documents == [evidence]
    assert answer.validation.valid is True


def test_project_architecture_is_extracted_from_matching_project_section() -> None:
    heading = _doc(
        "EvidenceFlow - Multi-Agent RAG Platform Python, LangGraph, FastAPI, "
        "Qdrant, Ollama, Docker\n"
        "• Developed a multi-agent RAG platform for document ingestion and "
        "evidence-grounded question answering.",
        source="resume.pdf",
        chunk_id=2,
    )
    continuation = _doc(
        "EvidenceFlow workflows for query rewriting and claim-level grounding.\n"
        "• Implemented hybrid search with dense retrieval and BM25.",
        source="resume.pdf",
        chunk_id=3,
    )

    answer = extract_supported_answer(
        "Describe the EvidenceFlow project architecture.",
        [heading, continuation],
    )

    assert answer is not None
    assert answer.intent is QuestionIntent.PROJECT_ARCHITECTURE
    assert len(answer.documents) == 2
    assert "evidence-grounded question answering" in answer.text
    assert "dense retrieval and BM25" in answer.text
    assert answer.validation.valid is True


def test_validation_rejects_missing_extra_and_unsupported_items() -> None:
    result = validate_items(
        ("Dense vector retrieval", "BM25 keyword retrieval"),
        (
            "Dense vector retrieval",
            "BM25 keyword retrieval",
            "Cross-encoder reranking",
        ),
        "Dense vector retrieval and BM25 with Reciprocal Rank Fusion, "
        "followed by cross-encoder reranking.",
        prohibited_terms=("cross-encoder reranking",),
        expected_count=2,
    )

    assert result.valid is False
    assert result.missing_items == ()
    assert result.extra_items == ("Cross-encoder reranking",)
    assert result.prohibited_terms == ("cross-encoder reranking",)

    missing = validate_items(
        ("Dense vector retrieval", "BM25 keyword retrieval"),
        ("Dense vector retrieval",),
        "Dense vector retrieval and BM25.",
        expected_count=2,
    )
    assert missing.valid is False
    assert missing.missing_items == ("BM25 keyword retrieval",)

    unsupported = validate_items(
        ("Kubernetes",),
        ("Kubernetes",),
        "Python, LangGraph, FastAPI, Qdrant, Ollama, Docker.",
    )
    assert unsupported.valid is False
    assert unsupported.unsupported_items == ("Kubernetes",)
