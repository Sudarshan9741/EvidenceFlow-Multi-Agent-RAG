"""Intent-aware, evidence-derived answers for compact project facts."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from enum import Enum

from langchain_core.documents import Document


class QuestionIntent(str, Enum):
    GENERAL = "general"
    TECHNOLOGY_STACK = "technology_stack"
    RETRIEVAL_METHODS = "retrieval_methods"
    PROJECT_ARCHITECTURE = "project_architecture"
    PROGRAMMING_LANGUAGE = "programming_language"
    MACHINE_LEARNING_MODELS = "machine_learning_models"


@dataclass(frozen=True)
class AnswerValidation:
    valid: bool
    expected_items: tuple[str, ...]
    returned_items: tuple[str, ...]
    missing_items: tuple[str, ...]
    extra_items: tuple[str, ...]
    unsupported_items: tuple[str, ...]
    prohibited_terms: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceAnswer:
    intent: QuestionIntent
    text: str
    documents: list[Document]
    validation: AnswerValidation


_QUESTION_WORDS = frozenset(
    {
        "what",
        "which",
        "who",
        "where",
        "when",
        "why",
        "how",
        "describe",
        "explain",
        "summarize",
        "outline",
        "discuss",
        "list",
        "name",
        "identify",
        "give",
        "tell",
    }
)
_PROJECT_TOKEN_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*\b")
_LANGUAGE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:TypeScript|JavaScript|Python|Kotlin|"
    r"Java|Scala|Swift|Rust|Ruby|PHP|Go|C\+\+|C#|C)(?=$|[\s,])",
    re.IGNORECASE,
)
_LIST_BULLET_RE = re.compile(r"^\s*[-*•]\s*")
_PROJECT_HEADING_SEPARATOR_RE = re.compile(r"^\s*[-–—:]\s*")
_BM25_RE = re.compile(r"\bBM25\b", re.IGNORECASE)


def classify_question(question: str) -> QuestionIntent:
    normalized = question.casefold()
    if re.search(r"\b(?:machine learning|ml)\s+models?\b", normalized):
        return QuestionIntent.MACHINE_LEARNING_MODELS
    if re.search(r"\b(?:retrieval methods?|retrievers?)\b", normalized):
        return QuestionIntent.RETRIEVAL_METHODS
    if re.search(
        r"\bprogramming languages?\b"
        r"|\blanguage\s+(?:was|were|is|are)\s+used\b"
        r"|\blanguages?\s+(?:did\s+I\s+)?use\b",
        normalized,
    ):
        return QuestionIntent.PROGRAMMING_LANGUAGE
    if re.search(
        r"\b(?:technology|technologies|tech)\s+stack\b"
        r"|\b(?:which|what)\s+technologies\b",
        normalized,
    ):
        return QuestionIntent.TECHNOLOGY_STACK
    if re.search(
        r"\b(?:architecture|architectural|components|workflows)\b"
        r"|\bhow\b.+\b(?:built|designed|structured)\b",
        normalized,
    ):
        return QuestionIntent.PROJECT_ARCHITECTURE
    return QuestionIntent.GENERAL


def validate_items(
    expected_items: tuple[str, ...],
    returned_items: tuple[str, ...],
    evidence_text: str,
    *,
    prohibited_terms: tuple[str, ...] = (),
    expected_count: int | None = None,
) -> AnswerValidation:
    """Require exact item coverage, no extras, source support, and role exclusions."""
    expected_keys = {_item_key(item) for item in expected_items}
    returned_keys = {_item_key(item) for item in returned_items}
    missing = tuple(item for item in expected_items if _item_key(item) not in returned_keys)
    extra = tuple(item for item in returned_items if _item_key(item) not in expected_keys)
    unsupported = tuple(
        item for item in returned_items if not _item_supported(item, evidence_text)
    )
    evidence_lower = evidence_text.casefold()
    prohibited = tuple(
        term for term in prohibited_terms if term.casefold() in evidence_lower
        and term.casefold() in " ".join(returned_items).casefold()
    )
    count_valid = expected_count is None or len(returned_items) == expected_count
    valid = not (missing or extra or unsupported or prohibited) and count_valid
    return AnswerValidation(
        valid=valid,
        expected_items=expected_items,
        returned_items=returned_items,
        missing_items=missing,
        extra_items=extra,
        unsupported_items=unsupported,
        prohibited_terms=prohibited,
    )


def extract_supported_answer(
    question: str,
    documents: list[Document],
) -> EvidenceAnswer | None:
    """Build a compact factual answer only from an intent-matched passage."""
    intent = classify_question(question)
    if intent is QuestionIntent.GENERAL or not documents:
        return None

    if intent is QuestionIntent.RETRIEVAL_METHODS:
        evidence = _retrieval_evidence(question, documents)
        if evidence is None:
            return None
        document, items = evidence
        expected = tuple(items)
        answer = _render_items(expected)
        validation = validate_items(
            expected,
            expected,
            document.page_content,
            prohibited_terms=("Reciprocal Rank Fusion", "cross-encoder", "reranking"),
            expected_count=2,
        )
        return EvidenceAnswer(intent, answer, [document], validation)

    subject = _project_subject(question)
    if not subject:
        return None

    heading = _project_heading(documents, subject)
    if heading is None:
        return None
    heading_document, heading_line_index, heading_line = heading

    if intent in {
        QuestionIntent.TECHNOLOGY_STACK,
        QuestionIntent.PROGRAMMING_LANGUAGE,
    }:
        items = _stack_items(heading_line)
        if intent is QuestionIntent.PROGRAMMING_LANGUAGE:
            items = [item for item in items if _LANGUAGE_RE.fullmatch(item)]
        if not items:
            return None
        expected = tuple(items)
        if intent is QuestionIntent.PROGRAMMING_LANGUAGE:
            answer = f"{subject} uses {_render_items(expected)}."
        else:
            answer = f"{subject} technology stack: {_render_items(expected)}."
        validation = validate_items(expected, expected, heading_line)
        return EvidenceAnswer(intent, answer, [heading_document], validation)

    if intent is QuestionIntent.MACHINE_LEARNING_MODELS:
        project_text = _project_section_text(
            heading_document, heading_line_index
        )
        items = _model_items(project_text, subject)
        if items is None:
            return None
        expected = tuple(items)
        answer = _render_items(expected)
        validation = validate_items(expected, expected, project_text)
        return EvidenceAnswer(intent, answer, [heading_document], validation)

    if intent is QuestionIntent.PROJECT_ARCHITECTURE:
        project_documents = _project_section_documents(
            documents, heading_document, heading_line_index
        )
        bullets = _architecture_bullets(
            project_documents, heading_document, heading_line_index
        )
        if not bullets:
            return None
        expected = tuple(bullets)
        evidence_text = " ".join(doc.page_content for doc in project_documents)
        validation = validate_items(expected, expected, evidence_text)
        answer = "\n".join(f"- {bullet}" for bullet in bullets)
        return EvidenceAnswer(intent, answer, project_documents, validation)

    return None


def _retrieval_evidence(
    question: str,
    documents: list[Document],
) -> tuple[Document, list[str]] | None:
    subject = _project_subject(question)
    if not subject:
        return None
    heading = _project_heading(documents, subject)
    if heading is None:
        return None
    heading_document, heading_line_index, _ = heading
    project_documents = _project_section_documents(
        documents, heading_document, heading_line_index
    )
    for document in project_documents:
        match = re.search(
            r"\bhybrid\s+search\s*\(([^)]*)\)",
            document.page_content,
            re.IGNORECASE,
        )
        if not match:
            continue
        methods = re.split(
            r"\bwith\s+(?:reciprocal\s+rank\s+fusion|rrf)\b",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        items = [
            _clean_item(item)
            for item in re.split(r"\s+(?:and|&)\s+", methods, flags=re.IGNORECASE)
            if _clean_item(item)
        ]
        if len(items) == 2 and _BM25_RE.search(methods):
            items = [
                "Dense vector retrieval"
                if re.fullmatch(
                    r"dense(?:\s+vector)?\s+retrieval", item, re.IGNORECASE
                )
                else "BM25 keyword retrieval"
                if _BM25_RE.fullmatch(item)
                else item
                for item in items
            ]
            return document, items
    return None


def _project_subject(question: str) -> str:
    tokens = _PROJECT_TOKEN_RE.findall(question)
    if tokens and tokens[0].casefold() in _QUESTION_WORDS:
        tokens = tokens[1:]
    return " ".join(tokens)


def _project_heading(
    documents: list[Document], subject: str
) -> tuple[Document, int, str] | None:
    subject_lower = subject.casefold()
    for document in documents:
        for line_index, line in enumerate(document.page_content.splitlines()):
            position = line.casefold().find(subject_lower)
            if position < 0:
                continue
            suffix = line[position + len(subject) :]
            if _PROJECT_HEADING_SEPARATOR_RE.match(suffix):
                return document, line_index, line
    return None


def _stack_items(heading_line: str) -> list[str]:
    language = _LANGUAGE_RE.search(heading_line)
    if language is None:
        return []
    stack = re.split(r"[•|]", heading_line[language.start() :], maxsplit=1)[0]
    return [
        _clean_item(item)
        for item in stack.split(",")
        if _clean_item(item)
    ]


def _model_items(text: str, subject: str) -> list[str] | None:
    if subject.casefold() not in text.casefold():
        return None
    match = re.search(
        r"\b(?:ML|machine-learning|machine learning)\s+models?\s*"
        r"\(([^()]*)\)",
        text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    items = [
        _clean_item(item)
        for item in match.group(1).split(",")
        if _clean_item(item)
    ]
    return items or None


def _project_section_text(document: Document, heading_line_index: int) -> str:
    lines = document.page_content.splitlines()
    selected = [lines[heading_line_index]]
    for line in lines[heading_line_index + 1 :]:
        if _is_project_heading(line):
            break
        selected.append(line)
    return "\n".join(selected)


def _project_section_documents(
    documents: list[Document],
    heading_document: Document,
    heading_line_index: int,
) -> list[Document]:
    document_id = heading_document.metadata.get("document_id")
    heading_chunk = heading_document.metadata.get("chunk_id")
    selected = [
        document
        for document in documents
        if document.metadata.get("document_id") == document_id
        and (
            heading_chunk is None
            or document.metadata.get("chunk_id") is None
            or heading_chunk <= document.metadata["chunk_id"] <= heading_chunk + 1
        )
    ]
    return sorted(
        selected,
        key=lambda document: document.metadata.get("chunk_id", 0),
    )


def _architecture_bullets(
    documents: list[Document],
    heading_document: Document,
    heading_line_index: int,
) -> list[str]:
    bullets: list[str] = []
    current: list[str] = []
    started = False

    def flush() -> None:
        if current:
            text = " ".join(" ".join(current).split())
            bullets.append(text)
            current.clear()

    for document in documents:
        lines = document.page_content.splitlines()
        start = (
            heading_line_index + 1
            if document is heading_document
            else 0
        )
        for line in lines[start:]:
            stripped = line.strip()
            if not stripped:
                continue
            if started and not _LIST_BULLET_RE.match(stripped) and re.search(
                r"\s[-–—]\s", stripped
            ) and _is_project_heading(stripped):
                flush()
                return bullets
            if _LIST_BULLET_RE.match(stripped):
                flush()
                current.append(_LIST_BULLET_RE.sub("", stripped))
                started = True
            elif started and current:
                existing = " ".join(current).casefold()
                if " ".join(stripped.split()).casefold() not in existing:
                    current.append(stripped)
    flush()
    return bullets


def _is_project_heading(line: str) -> bool:
    return bool(
        not _LIST_BULLET_RE.match(line)
        and re.match(r"^\s*[A-Z][A-Za-z0-9 .&/-]{2,}\s[-–—]\s", line)
    )


def _item_key(item: str) -> str:
    if _BM25_RE.fullmatch(item.strip()):
        return "bm25"
    if re.fullmatch(r"bm25\s+keyword\s+retrieval", item.strip(), re.IGNORECASE):
        return "bm25"
    return re.sub(r"[^a-z0-9]+", "", item.casefold())


def _clean_item(item: str) -> str:
    return item.strip().strip(" .;,:")


def _item_supported(item: str, evidence_text: str) -> bool:
    if _item_key(item) == "bm25":
        return bool(_BM25_RE.search(evidence_text))
    normalized_item = " ".join(item.casefold().split())
    normalized_evidence = " ".join(evidence_text.casefold().split())
    return normalized_item in normalized_evidence


def _render_items(items: tuple[str, ...]) -> str:
    if len(items) < 2:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"
