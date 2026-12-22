import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, StateGraph
from pydantic import ValidationError

from rag_engine.agents.answer_validation import (
    QuestionIntent,
    classify_question,
    extract_supported_answer,
)
from rag_engine.agents.state import AgentState
from rag_engine.config.settings import Settings
from rag_engine.evaluation.claim_grounding import (
    attach_supported_citations,
    parse_citations,
    split_into_sentences,
    verify_claims_with_settings,
)
from rag_engine.evaluation.hallucination import verify_answer_confidence
from rag_engine.ingestion.dedup import chunk_hash
from rag_engine.ingestion.identifiers import stable_chunk_ref, stable_document_id
from rag_engine.observability.counters import counters
from rag_engine.observability.logging import get_logger, log_event, now_ms
from rag_engine.retrieval.query_rewriter import rewrite_query
from rag_engine.retrieval.reranker import apply_reranker
from rag_engine.retrieval.retriever import build_retriever
from rag_engine.routing.model_router import ModelRouter
from rag_engine.utils.tokenization import count_tokens

_logger = get_logger("rag_engine.graph")

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence to answer confidently from the retrieved context."
)

# Channel name used to emit per-token deltas via langgraph's "custom" stream.
# The SSE bridge in api/main.py looks for this exact key.
ANSWER_TOKEN_CHANNEL = "answer.token"


def _stream_writer():
    """Return langgraph's stream writer, or a no-op outside a streaming context.

    When the graph is driven by `astream(..., stream_mode=["custom", ...])`
    the writer forwards tokens to the SSE bridge; when driven by `invoke()`
    (legacy `/query`, tests), there's no writer in scope and we fall through
    to a no-op so the node behaves identically.
    """
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:  # noqa: BLE001
        return lambda _payload: None


def _effective_settings(state: AgentState, settings: Settings) -> Settings:
    """Apply per-request overrides from ``state`` onto the deployment settings.

    Returns a new Settings instance if any override is set, otherwise the
    original. ``Settings.model_copy(update=...)`` is the Pydantic way; the
    underlying TypedDict means a missing key resolves to ``None`` here.
    """
    updates: dict[str, Any] = {}
    mode_override = state.get("override_claim_verifier_mode")
    if mode_override is not None:
        updates["claim_verifier_mode"] = mode_override
    structured_override = state.get("override_structured_answers")
    if structured_override is not None:
        updates["structured_answers"] = structured_override
    if not updates:
        return settings
    return settings.model_copy(update=updates)


def _append_trace(state: AgentState, node: str, duration_ms: float, **extras) -> list[dict]:
    """Append a per-node trace entry. Used by the UI's pipeline sidebar."""
    trace = list(state.get("pipeline_trace") or [])
    trace.append(
        {
            "node": node,
            "duration_ms": round(duration_ms, 2),
            "iteration": state.get("iteration", 0),
            **extras,
        }
    )
    return trace


def route_after_critique(state: AgentState, settings: Settings) -> str:
    """Decide what happens after the critic runs.

    Returns the next node name: ``"rewrite"`` to loop, ``"fallback"`` to refuse,
    or ``END`` when the answer is good enough to ship.

    Both the overall grounding score AND the per-claim grounding rate must
    clear their thresholds. The per-claim check is what catches answers
    that mention the right keywords overall but have individual sentences
    drifting away from cited chunks.
    """
    score = state.get("grounding_score", 0.0)
    claim_rate = state.get("grounded_claim_rate", 1.0)
    iteration = state.get("iteration", 0)

    answer_validation = state.get("answer_validation") or {}
    if state.get("generation_error") or (
        answer_validation.get("required")
        and not answer_validation.get("valid")
    ):
        return "fallback"

    overall_ok = score >= settings.grounding_threshold
    claims_ok = (
        not settings.enforce_per_claim_citations
        or claim_rate >= settings.min_grounded_claim_rate
    )

    if overall_ok and claims_ok:
        return END

    can_retry = (
        settings.enable_feedback_loop
        and iteration < settings.max_retry_iterations
    )
    if can_retry:
        return "rewrite"
    return "fallback"


def build_graph(settings: Settings):
    retriever = build_retriever(settings)
    router = ModelRouter(settings)

    def retrieve(state: AgentState) -> AgentState:
        trace_id = state.get("trace_id", "-")
        started = now_ms()
        documents = retriever.invoke(state["question"])
        reranked = apply_reranker(state["question"], documents, settings)
        duration = now_ms() - started
        counters().observe("graph.retrieve.latency_ms", duration)
        retrieval_metadata = []
        for document in reranked:
            metadata = document.metadata
            source = str(metadata.get("source", "unknown"))
            retrieval_metadata.append(
                {
                    "document_id": metadata.get("document_id")
                    or stable_document_id(source),
                    "chunk_ref": metadata.get("chunk_ref"),
                    "source_id": stable_document_id(source),
                    "source_type": source.rsplit(".", 1)[-1].lower()
                    if "." in source
                    else "",
                    "page": _citation_page(metadata),
                    "chunk_id": metadata.get("chunk_id"),
                    "dense_score": metadata.get("score"),
                    "rrf_score": metadata.get("rrf_score"),
                    "rerank_score": metadata.get("rerank_score"),
                    "final_score": metadata.get("final_score"),
                }
            )
        log_event(
            _logger,
            "graph.retrieve",
            trace_id=trace_id,
            duration_ms=round(duration, 2),
            n_candidates=len(documents),
            n_reranked=len(reranked),
            retrieval_mode=settings.retrieval_mode,
            reranker_mode=settings.reranker_mode,
            retrieved_documents=retrieval_metadata,
        )
        return {
            **state,
            "documents": reranked,
            "pipeline_trace": _append_trace(
                state,
                "retrieve",
                duration,
                n_candidates=len(documents),
                n_reranked=len(reranked),
            ),
        }

    def answer(state: AgentState) -> AgentState:
        trace_id = state.get("trace_id", "-")
        started = now_ms()
        effective = _effective_settings(state, settings)
        intent = classify_question(state["question"])
        answer_validation = None

        if intent is not QuestionIntent.GENERAL:
            extracted = extract_supported_answer(
                state["question"], state.get("documents", [])
            )
            if extracted is None or not extracted.validation.valid:
                duration = now_ms() - started
                validation_details = {
                    "required": True,
                    "valid": False,
                    "intent": intent.value,
                    "reason": (
                        "no_matching_evidence"
                        if extracted is None
                        else "extracted_items_failed_validation"
                    ),
                }
                warnings = list(state.get("warnings", []))
                if "answer_validation_failed" not in warnings:
                    warnings.append("answer_validation_failed")
                log_event(
                    _logger,
                    "graph.answer.validation.failed",
                    trace_id=trace_id,
                    intent=intent.value,
                    reason=validation_details["reason"],
                )
                return {
                    **state,
                    "answer": "",
                    "citations": [],
                    "documents": [],
                    "answer_intent": intent.value,
                    "answer_validation": validation_details,
                    "generation_error": "answer_validation_failed",
                    "warnings": warnings,
                    "pipeline_trace": _append_trace(
                        state,
                        "answer",
                        duration,
                        intent=intent.value,
                        validation="failed",
                    ),
                }

            context, context_documents = _format_context(
                extracted.documents, settings
            )
            if len(context_documents) != len(extracted.documents):
                extracted = extract_supported_answer(
                    state["question"], context_documents
                )
                if extracted is None or not extracted.validation.valid:
                    duration = now_ms() - started
                    return {
                        **state,
                        "answer": "",
                        "citations": [],
                        "documents": [],
                        "answer_intent": intent.value,
                        "answer_validation": {
                            "required": True,
                            "valid": False,
                            "intent": intent.value,
                            "reason": "evidence_excluded_by_context_limit",
                        },
                        "generation_error": "answer_validation_failed",
                        "warnings": [
                            *state.get("warnings", []),
                            "answer_validation_failed",
                        ],
                        "pipeline_trace": _append_trace(
                            state,
                            "answer",
                            duration,
                            intent=intent.value,
                            validation="failed",
                        ),
                    }
                context, context_documents = _format_context(
                    extracted.documents, settings
                )

            answer_text = extracted.text
            answer_validation = {
                "required": True,
                "intent": intent.value,
                "method": "evidence_extraction",
                **extracted.validation.to_dict(),
            }
            model_name = "evidence-extraction"
            _stream_writer()({ANSWER_TOKEN_CHANNEL: answer_text})
        else:
            context, context_documents = _format_context(
                state.get("documents", []), settings
            )
            if effective.structured_answers:
                llm = router.for_structured()
            else:
                llm = router.for_question(state["question"], context)

            prompt = _answer_prompt(state["question"], context)
            if effective.structured_answers:
                try:
                    answer_text = _generate_structured(llm, prompt)
                except (OutputParserException, ValidationError) as exc:
                    duration = now_ms() - started
                    counters().increment("graph.answer.structured_output.invalid")
                    log_event(
                        _logger,
                        "graph.answer.structured_output.invalid",
                        trace_id=trace_id,
                        error_type=type(exc).__name__,
                    )
                    warnings = list(state.get("warnings", []))
                    if "structured_output_invalid" not in warnings:
                        warnings.append("structured_output_invalid")
                    return {
                        **state,
                        "answer": "",
                        "citations": [],
                        "generation_error": "structured_output_invalid",
                        "warnings": warnings,
                        "pipeline_trace": _append_trace(
                            state,
                            "answer",
                            duration,
                            error="structured_output_invalid",
                        ),
                    }
            else:
                answer_text = _generate_streaming(llm, prompt)
            model_name = getattr(llm, "model", "unknown")

        answer_text = attach_supported_citations(
            answer_text,
            context_documents,
            effective.claim_support_threshold,
        )
        citations = [
            _citation(doc, index, answer_text)
            for index, doc in enumerate(context_documents, start=1)
        ]

        duration = now_ms() - started
        counters().observe("graph.answer.latency_ms", duration)
        cited_claims = sum(
            bool(parse_citations(sentence))
            for sentence in split_into_sentences(answer_text)
        )

        log_event(
            _logger,
            "graph.answer",
            trace_id=trace_id,
            duration_ms=round(duration, 2),
            model=model_name,
            answer_chars=len(answer_text),
            n_context_chunks=len(context_documents),
            n_cited_claims=cited_claims,
            answer_intent=intent.value,
            validation=(
                answer_validation.get("valid")
                if answer_validation is not None
                else None
            ),
        )

        return {
            **state,
            "documents": context_documents,
            "answer": answer_text,
            "citations": citations,
            "answer_intent": intent.value,
            "answer_validation": answer_validation,
            "pipeline_trace": _append_trace(
                state,
                "answer",
                duration,
                model=model_name,
                answer_chars=len(answer_text),
                intent=intent.value,
                validation=(
                    "passed"
                    if answer_validation is not None
                    else "not_applicable"
                ),
            ),
        }


    def critique(state: AgentState) -> AgentState:
        trace_id = state.get("trace_id", "-")
        started = now_ms()
        effective = _effective_settings(state, settings)
        confidence = verify_answer_confidence(state["answer"], state["documents"])
        score = confidence["grounding_score"]
        warnings = list(confidence["warnings"])

        report = verify_claims_with_settings(
            state["answer"],
            state["documents"],
            effective,
        )
        answer_validation = state.get("answer_validation") or {}
        if (
            answer_validation.get("required")
            and not answer_validation.get("valid")
        ):
            warnings.append("answer_validation_failed")
        claim_rate = report.grounded_claim_rate
        if (
            settings.enforce_per_claim_citations
            and report.claims
            and claim_rate < settings.min_grounded_claim_rate
        ):
            warnings.append("low_per_claim_grounding")

        counters().observe("graph.critique.grounded_claim_rate", claim_rate)
        duration = now_ms() - started
        log_event(
            _logger,
            "graph.critique",
            trace_id=trace_id,
            grounding_score=score,
            grounded_claim_rate=claim_rate,
            n_claims=len(report.claims),
            n_ungrounded=len(report.ungrounded),
            warnings=warnings,
        )
        return {
            **state,
            "grounding_score": score,
            "warnings": warnings,
            "grounded_claim_rate": claim_rate,
            "claim_grounding": [
                {
                    "sentence": c.sentence,
                    "cited_indices": list(c.cited_indices),
                    "valid_indices": list(c.valid_indices),
                    "support_score": c.support_score,
                    "is_grounded": c.is_grounded,
                }
                for c in report.claims
            ],
            "pipeline_trace": _append_trace(
                state,
                "critique",
                duration,
                grounding_score=score,
                grounded_claim_rate=claim_rate,
                n_claims=len(report.claims),
            ),
        }

    def rewrite(state: AgentState) -> AgentState:
        trace_id = state.get("trace_id", "-")
        started = now_ms()
        original = state.get("original_question") or state["question"]
        rewritten = rewrite_query(original, state.get("documents", []))
        next_iteration = state.get("iteration", 0) + 1
        duration = now_ms() - started
        counters().increment("graph.rewrite.invocations")
        counters().observe("graph.iteration", next_iteration)
        log_event(
            _logger,
            "graph.rewrite",
            trace_id=trace_id,
            iteration=next_iteration,
            rewritten_chars=len(rewritten),
        )
        return {
            **state,
            "question": rewritten,
            "iteration": next_iteration,
            "pipeline_trace": _append_trace(
                {**state, "iteration": next_iteration},
                "rewrite",
                duration,
                rewritten_chars=len(rewritten),
            ),
        }

    def fallback(state: AgentState) -> AgentState:
        trace_id = state.get("trace_id", "-")
        if state.get("generation_error"):
            reason = state["generation_error"]
        elif not state.get("documents"):
            reason = "no_retrieved_context"
        elif (
            settings.enforce_per_claim_citations
            and state.get("grounded_claim_rate", 1.0) < settings.min_grounded_claim_rate
        ):
            reason = "low_per_claim_grounding"
        else:
            reason = "low_grounding_after_retry"
        warnings = list(state.get("warnings", []))
        if reason not in warnings:
            warnings.append(reason)
        counters().increment("graph.fallback.invocations")
        counters().increment(f"graph.fallback.reason.{reason}")
        log_event(
            _logger,
            "graph.fallback",
            trace_id=trace_id,
            reason=reason,
            iteration=state.get("iteration", 0),
        )
        return {
            **state,
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "citations": [],
            "status": "insufficient_evidence",
            "warnings": warnings,
            "claim_grounding": [],
            "pipeline_trace": _append_trace(state, "fallback", 0.0, reason=reason),
        }

    def finalize_ok(state: AgentState) -> AgentState:
        trace_id = state.get("trace_id", "-")
        counters().increment("graph.finalize.ok")
        log_event(
            _logger,
            "graph.finalize",
            trace_id=trace_id,
            grounding_score=state.get("grounding_score", 0.0),
            iteration=state.get("iteration", 0),
        )
        traced = _append_trace(state, "finalize", 0.0)
        if state.get("status"):
            return {**state, "pipeline_trace": traced}
        return {**state, "status": "ok", "pipeline_trace": traced}

    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("answer", answer)
    workflow.add_node("critique", critique)
    workflow.add_node("rewrite", rewrite)
    workflow.add_node("fallback", fallback)
    workflow.add_node("finalize", finalize_ok)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "answer")
    workflow.add_edge("answer", "critique")
    workflow.add_conditional_edges(
        "critique",
        lambda state: route_after_critique(state, settings),
        {"rewrite": "rewrite", "fallback": "fallback", END: "finalize"},
    )
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("fallback", END)
    workflow.add_edge("finalize", END)
    return workflow.compile()


def _format_context(
    documents: list[Document], settings: Settings
) -> tuple[str, list[Document]]:
    parts: list[str] = []
    included: list[Document] = []
    used_tokens = 0
    for index, doc in enumerate(documents, start=1):
        metadata = doc.metadata
        source = metadata.get("source", "unknown")
        document_id = metadata.get("document_id") or stable_document_id(str(source))
        content_hash = metadata.get("content_hash") or chunk_hash(doc.page_content)
        chunk_ref = metadata.get("chunk_ref") or stable_chunk_ref(
            str(document_id), str(content_hash)
        )
        page = _citation_page(metadata)
        chunk = (
            f"[{index}] Source: {source}\n"
            f"Page: {page if page is not None else 'not provided'}\n"
            f"Chunk ID: {chunk_ref}\n"
            f"Content: {doc.page_content}\n"
        )
        chunk_tokens = count_tokens(chunk, encoding_name=settings.token_encoding)
        if used_tokens + chunk_tokens > settings.max_context_tokens:
            break
        parts.append(chunk)
        included.append(doc)
        used_tokens += chunk_tokens
    return "\n".join(parts), included


def _generate_streaming(llm, prompt: str) -> str:
    """Default path: stream tokens out via the langgraph custom channel."""
    writer = _stream_writer()
    chunks: list[str] = []
    for chunk in llm.stream(prompt):
        delta = getattr(chunk, "content", "") or ""
        if delta:
            chunks.append(delta)
            writer({ANSWER_TOKEN_CHANNEL: delta})
    return "".join(chunks)


def _generate_structured(llm, prompt: str) -> str:
    """Structured-output path: force {claims: [{text, citations[]}]} JSON via
    the model's function-call API, then flatten back into ``[n]``-marker text
    so the rest of the pipeline (per-claim verifier, frontend) is unchanged.

    Token streaming is bypassed in this mode — the model emits the JSON
    object atomically.
    """
    from rag_engine.agents.structured_answer import (
        StructuredAnswer,
        render_structured_answer,
    )

    # Ollama 0.3.x accepts JSON mode's string format, not a JSON Schema object.
    structured_llm = llm.with_structured_output(
        StructuredAnswer,
        method="json_mode",
    )
    result = structured_llm.invoke(prompt)
    if not isinstance(result, StructuredAnswer):
        # ``with_structured_output`` may return a dict for some backends;
        # coerce so render_structured_answer works regardless.
        result = StructuredAnswer.model_validate(result)
    return render_structured_answer(result)



def _answer_prompt(question: str, context: str) -> str:
    return (
        "You are a precise, evidence-grounded RAG assistant.\n"
        "Answer the question using ONLY the provided context.\n\n"
        "Rules:\n"
        "1. Read the context carefully before answering.\n"
        "2. Identify the exact fact that answers the question.\n"
        "3. Preserve the meaning and relationships stated in the context.\n"
        "4. Do not confuse different technologies or their responsibilities.\n"
        "5. Never substitute one technology for another.\n"
        "6. Do not use outside knowledge or make assumptions.\n"
        "7. Every factual sentence must include supporting citation markers.\n"
        "8. If the answer is not supported by context, say that "
        "there is insufficient evidence.\n"
        "9. If a context passage directly answers the question, answer from "
        "that passage; do not claim information is missing just because other "
        "details are absent.\n"
        "10. For a count question, return exactly the requested number of "
        "items and omit adjacent pipeline stages. Dense vector retrieval and "
        "BM25 are retrievers; Reciprocal Rank Fusion combines rankings, and a "
        "cross-encoder reranks candidates. If asked for retrieval methods, "
        "name only the retrievers. For a labeled stack/list, include every "
        "listed item, not a subset.\n"
        "11. For a named project's technology stack, use the full list beside "
        "that project's heading. Do not infer that a project uses a tool merely "
        "because a generic passage mentions it.\n"
        "12. Keep the answer short and precise.\n\n"
        f"Question:\n{question}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )



def _citation(
    document: Document,
    index: int,
    answer_text: str | None = None,
) -> dict[str, object]:
    # Truncated content lets the UI render a hover preview without making the
    # response payload unbounded. Keep this small; the full chunk lives in
    # Qdrant if a caller really needs it.
    snippet = document.page_content.strip().replace("\n", " ")
    if len(snippet) > 240:
        snippet = _citation_snippet(snippet, answer_text or "")
    metadata = document.metadata
    source = str(metadata.get("source", "unknown"))
    document_id = metadata.get("document_id") or stable_document_id(source)
    content_hash = metadata.get("content_hash") or chunk_hash(document.page_content)
    chunk_ref = metadata.get("chunk_ref") or stable_chunk_ref(
        str(document_id), str(content_hash)
    )
    score = next(
        (
            metadata.get(key)
            for key in ("final_score", "score", "rrf_score", "rerank_score")
            if metadata.get(key) is not None
        ),
        None,
    )
    return {
        "id": index,
        "document_id": document_id,
        "chunk_id": metadata.get("chunk_id"),
        "chunk_ref": chunk_ref,
        "source": source,
        "page": _citation_page(metadata),
        "score": score,
        "content": snippet,
    }


def _citation_snippet(text: str, answer_text: str) -> str:
    limit = 237
    terms = {
        term.casefold()
        for term in re.findall(r"\b[A-Za-z][A-Za-z0-9+#.-]{2,}\b", answer_text)
        if term.casefold()
        not in {"the", "and", "for", "with", "from", "uses", "used", "stack"}
    }
    candidates = {0}
    for match in re.finditer(r"\b[A-Za-z][A-Za-z0-9+#.-]{2,}\b", text):
        if match.group(0).casefold() in terms:
            candidates.add(match.start())

    start = max(
        candidates,
        key=lambda candidate: (
            sum(
                bool(
                    re.search(
                        rf"(?<!\w){re.escape(term)}(?!\w)",
                        text[candidate : candidate + limit],
                        re.IGNORECASE,
                    )
                )
                for term in terms
            ),
            -candidate,
        ),
    )
    end = min(start + limit, len(text))
    prefix = "…" if start else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def _citation_page(metadata: dict[str, Any]) -> int | None:
    page_label = metadata.get("page_label")
    if page_label is not None:
        try:
            return int(page_label)
        except (TypeError, ValueError):
            pass
    page = metadata.get("page")
    if isinstance(page, int) and not isinstance(page, bool):
        return page + 1
    return None
