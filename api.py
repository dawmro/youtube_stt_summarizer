"""Headless REST API for the YouTube STT Summarizer & Q&A application.

The API exposes the same pipeline as the Gradio UI (speech-to-text, hierarchical
summarization, hybrid retrieval Q&A) over HTTP so that other clients (web apps,
mobile apps, scripts) can use it.

Design rationale
----------------
* **Stateless requests.** Every request builds its own ``SessionState``; no
  Gradio session or server-side conversation is shared, so concurrent clients
  cannot affect each other.
* **Pipeline reuse.** All business logic lives in ``app.py``. This module only
  validates input, adapts the pipeline to HTTP and shapes the output.
* **NDJSON streaming.** Long-running tasks (transcription, summarization)
  stream one JSON object per line, so clients get live progress and no request
  waits for a single long response.
* **Non-blocking streaming.** The pipeline generators are synchronous and
  CPU/IO heavy. They are consumed by plain (sync) generators, which Starlette
  iterates in a worker thread, so the event loop stays responsive.
* **Dependency injection.** The loaded models are stored on ``app.state`` and
  provided through ``get_runtime``. Tests can replace it with
  ``app.dependency_overrides`` without loading real models.
* **Typed contracts.** Pydantic models validate input and drive the generated
  OpenAPI documentation at ``/docs`` and ``/redoc``.

Streaming protocol
------------------
Each line of an NDJSON response is a JSON object with a ``stage`` field
(``"stt"``, ``"summary"`` or ``"pipeline"``). Progress events contain
``progress`` (0-100) and ``message``. Failures are reported in-band as an event
with an ``error`` field, because the HTTP status line has already been sent
once streaming starts.

Configuration
-------------
``API_CORS_ORIGINS``: comma-separated list of allowed browser origins.
Defaults to local development origins.
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import (
    CFG,
    PATHS,
    RuntimeDeps,
    SessionState,
    TranscriptSegment,
    build_context_with_sources,
    build_runtime,
    estimate_tokens,
    fetch_transcript_from_stt_stream,
    get_or_create_chunks,
    get_or_create_vector_store,
    get_prompt_template,
    get_video_id,
    hybrid_search,
    init_db,
    render_clickable_answer,
    run_llm_dynamic,
    summarize_transcript_stream,
)

logger = logging.getLogger("api")

API_VERSION = "0.3.0"
NDJSON_MEDIA_TYPE = "application/x-ndjson"
DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://localhost:7860"
MAX_PROMPT_LENGTH = 8_000
MAX_QUESTION_LENGTH = 2_000
NO_EVIDENCE_ANSWER = "I couldn't find relevant transcript evidence for that question."


# --------------------------------------------------------------------------- #
# Application lifecycle
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load models once at startup and release them at shutdown.

    Loading Whisper, the Ollama clients and the database is expensive, so it
    happens once per process. The runtime is stored on ``application.state``
    instead of a module-level global, which keeps it injectable and testable.
    """
    logger.info("Initializing API runtime (Whisper, Ollama, vector DB)...")
    PATHS.ensure()
    init_db()
    application.state.runtime = build_runtime()
    logger.info("API runtime ready.")
    try:
        yield
    finally:
        logger.info("Shutting down API runtime.")
        application.state.runtime = None


def get_runtime(request: Request) -> RuntimeDeps:
    """FastAPI dependency returning the loaded runtime.

    Raises:
        HTTPException: 503 if models are not loaded yet (for example while the
            server is still starting up).
    """
    runtime: Optional[RuntimeDeps] = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Runtime not initialized yet.")
    return runtime


app = FastAPI(
    title="YouTube STT Summarizer API",
    version=API_VERSION,
    description=(
        "Transcribe YouTube videos locally, summarize them and ask "
        "timestamp-cited questions using hybrid dense + BM25 retrieval."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Browser clients must be explicitly allowed. A wildcard origin combined with
# credentials is rejected by browsers and unsafe, so credentials are disabled.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("API_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class HealthResponse(BaseModel):
    """Readiness report returned by ``GET /health``."""

    status: Literal["ok"]
    models_loaded: bool
    vector_db: str = Field(description="Vector store backend in use.")
    whisper_model: str = Field(description="Configured Whisper model size.")
    llm_model: str = Field(description="Configured Ollama chat model.")


class VideoRequest(BaseModel):
    """Base request: a YouTube video URL (watch, youtu.be, shorts, embed, live)."""

    video_url: str = Field(min_length=1, description="YouTube video URL.")


class TranscribeRequest(VideoRequest):
    """Request body for ``POST /transcribe``."""


class SummarizeRequest(VideoRequest):
    """Request body for ``POST /summarize``."""

    prompt_override: Optional[str] = Field(
        default=None,
        max_length=MAX_PROMPT_LENGTH,
        description="Custom prompt template. Use {transcript}, {chunk} or {summaries}.",
    )


class QARequest(VideoRequest):
    """Request body for ``POST /qa``."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    top_k: int = Field(
        default=CFG.retrieval_top_k,
        ge=1,
        le=10,
        description="Number of transcript chunks retrieved as evidence.",
    )
    prompt_override: Optional[str] = Field(
        default=None,
        max_length=MAX_PROMPT_LENGTH,
        description="Custom QA prompt. Use {context}, {question} and {chat_history}.",
    )


class SourceRefResponse(BaseModel):
    """A transcript passage cited in an answer, with a deep link to the video."""

    start: float = Field(description="Passage start time in seconds.")
    end: float = Field(description="Passage end time in seconds.")
    label: str = Field(description="Human-readable time range, HH:MM:SS - HH:MM:SS.")
    url: str = Field(description="YouTube link that starts at the passage.")
    chunk_id: Optional[int]
    text: str = Field(description="Transcript text of the cited passage.")


class QAResponse(BaseModel):
    """Answer with its supporting evidence."""

    answer: str = Field(description="Answer with [S#] citations rendered as links.")
    sources: List[SourceRefResponse]
    context_tokens: int = Field(description="Estimated tokens in the retrieved context.")
    hybrid_scores: List[float] = Field(
        description="Fused dense + BM25 score for each retrieved chunk."
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _require_valid_video_url(video_url: str) -> None:
    """Reject non-YouTube or malformed URLs before any expensive work starts.

    Raises:
        HTTPException: 422 if the URL is not a supported YouTube video URL.
    """
    if get_video_id(video_url) is None:
        raise HTTPException(status_code=422, detail="Invalid YouTube URL.")


def _event(stage: str, **fields: Any) -> str:
    """Serialize one NDJSON event: a JSON object followed by a newline."""
    return json.dumps({"stage": stage, **fields}) + "\n"


def _load_transcript(
    video_url: str, runtime: RuntimeDeps
) -> Tuple[Optional[str], Optional[List[TranscriptSegment]]]:
    """Run the STT pipeline to completion and return the final transcript.

    Uses the cached transcript when one exists, so repeated calls are cheap.

    Returns:
        ``(transcript, segments)``, or ``(None, None)`` if the pipeline
        produced no usable result.
    """
    transcript: Optional[str] = None
    segments: Optional[List[TranscriptSegment]] = None
    for update in fetch_transcript_from_stt_stream(video_url, runtime):
        if update.transcript and update.segments:
            transcript, segments = update.transcript, update.segments
    return transcript, segments


def _to_source_response(ref: Any) -> SourceRefResponse:
    """Convert an internal source reference into its API representation."""
    return SourceRefResponse(
        start=ref.start,
        end=ref.end,
        label=ref.label,
        url=ref.url,
        chunk_id=ref.chunk_id,
        text=ref.text,
    )


def _ndjson_response(events: Iterator[str]) -> StreamingResponse:
    """Wrap an event iterator in an NDJSON streaming response.

    ``events`` must be a synchronous iterator: Starlette consumes it in a
    worker thread, so blocking model calls do not stall other requests.
    """
    return StreamingResponse(events, media_type=NDJSON_MEDIA_TYPE)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["system"],
    summary="Readiness check",
    responses={503: {"description": "Models are still loading."}},
)
def health(_: RuntimeDeps = Depends(get_runtime)) -> HealthResponse:
    """Report whether models are loaded and the API can serve requests."""
    return HealthResponse(
        status="ok",
        models_loaded=True,
        vector_db="qdrant",
        whisper_model=CFG.whisper_model_size,
        llm_model=CFG.llm_model,
    )


@app.post(
    "/transcribe",
    tags=["pipeline"],
    summary="Transcribe a video (NDJSON stream)",
    response_class=StreamingResponse,
    responses={
        200: {"content": {NDJSON_MEDIA_TYPE: {}}, "description": "Progress events."},
        422: {"description": "Invalid YouTube URL."},
        503: {"description": "Models are still loading."},
    },
)
def transcribe(
    req: TranscribeRequest, runtime: RuntimeDeps = Depends(get_runtime)
) -> StreamingResponse:
    """Stream download, conversion and Whisper transcription progress.

    Events have ``stage="stt"``, ``progress`` and ``message``. The final event
    also includes ``transcript`` and ``segments``. A failure is reported as an
    event with an ``error`` field.
    """
    _require_valid_video_url(req.video_url)

    def events() -> Iterator[str]:
        try:
            for update in fetch_transcript_from_stt_stream(req.video_url, runtime):
                payload: Dict[str, Any] = {
                    "progress": update.progress,
                    "message": update.message,
                }
                if update.transcript:
                    payload["transcript"] = update.transcript
                if update.segments:
                    payload["segments"] = [s.to_dict() for s in update.segments]
                yield _event("stt", **payload)
        except Exception:
            logger.exception("Transcription failed")
            yield _event("stt", error="Transcription failed.", progress=0)

    return _ndjson_response(events())


@app.post(
    "/summarize",
    tags=["pipeline"],
    summary="Transcribe and summarize a video (NDJSON stream)",
    response_class=StreamingResponse,
    responses={
        200: {"content": {NDJSON_MEDIA_TYPE: {}}, "description": "Progress events."},
        422: {"description": "Invalid YouTube URL."},
        503: {"description": "Models are still loading."},
    },
)
def summarize(
    req: SummarizeRequest, runtime: RuntimeDeps = Depends(get_runtime)
) -> StreamingResponse:
    """Stream transcription followed by direct or hierarchical summarization.

    Phase one emits ``stage="stt"`` events; phase two emits ``stage="summary"``
    events and the last one carries the final ``summary``. Failures are
    reported as an event with an ``error`` field.
    """
    _require_valid_video_url(req.video_url)

    def events() -> Iterator[str]:
        try:
            transcript: Optional[str] = None
            segments: Optional[List[TranscriptSegment]] = None

            for update in fetch_transcript_from_stt_stream(req.video_url, runtime):
                if update.transcript and update.segments:
                    transcript, segments = update.transcript, update.segments
                yield _event("stt", progress=update.progress, message=update.message)

            if not transcript or not segments:
                yield _event("stt", error="Failed to fetch transcript.", progress=0)
                return

            state = SessionState()
            state.set_transcript(req.video_url, transcript, segments)

            for update in summarize_transcript_stream(
                state.processed_transcript, runtime, req.prompt_override or ""
            ):
                payload: Dict[str, Any] = {
                    "progress": update.progress,
                    "message": update.message,
                }
                if update.summary:
                    payload["summary"] = update.summary
                yield _event("summary", **payload)
        except Exception:
            logger.exception("Summarization pipeline failed")
            yield _event("pipeline", error="Summarization failed.")

    return _ndjson_response(events())


@app.post(
    "/qa",
    response_model=QAResponse,
    tags=["pipeline"],
    summary="Ask a cited question about a video",
    responses={
        400: {"description": "Transcript could not be fetched."},
        422: {"description": "Invalid YouTube URL or request body."},
        500: {"description": "Answer generation failed."},
        503: {"description": "Models are still loading."},
    },
)
def qa(req: QARequest, runtime: RuntimeDeps = Depends(get_runtime)) -> QAResponse:
    """Answer a question using hybrid retrieval over the video transcript.

    The request is stateless: it uses the cached transcript (or transcribes the
    video first), retrieves the most relevant chunks using dense + BM25 search,
    asks the LLM to answer from that evidence only, and renders ``[S#]``
    citations as timestamp links. No conversation history is kept.

    This is a plain ``def`` endpoint on purpose: FastAPI runs it in a worker
    thread, so the blocking pipeline does not stall the event loop.
    """
    _require_valid_video_url(req.video_url)

    try:
        transcript, segments = _load_transcript(req.video_url, runtime)
        if not transcript or not segments:
            raise HTTPException(
                status_code=400, detail="Failed to fetch or cache transcript."
            )

        state = SessionState()
        state.set_transcript(req.video_url, transcript, segments)
        get_or_create_chunks(state, runtime)
        vector_store = get_or_create_vector_store(state, runtime)

        docs, _ = hybrid_search(
            question=req.question,
            vector_store=vector_store,
            chunks=state.chunks,
            embeddings=runtime.embeddings,
            top_k=req.top_k,
        )
        if not docs:
            return QAResponse(
                answer=NO_EVIDENCE_ANSWER,
                sources=[],
                context_tokens=0,
                hybrid_scores=[],
            )

        context, source_lookup = build_context_with_sources(docs, state.video_id)
        template = req.prompt_override or get_prompt_template(runtime.qa_chain)
        raw_answer = run_llm_dynamic(
            runtime.llm,
            template,
            {"context": context, "question": req.question, "chat_history": "None"},
        )

        return QAResponse(
            answer=render_clickable_answer(raw_answer, source_lookup),
            sources=[_to_source_response(ref) for ref in source_lookup.values()],
            context_tokens=estimate_tokens(context),
            hybrid_scores=[doc.metadata.get("hybrid_score", 0.0) for doc in docs],
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("QA pipeline error")
        raise HTTPException(status_code=500, detail="Answer generation failed.")