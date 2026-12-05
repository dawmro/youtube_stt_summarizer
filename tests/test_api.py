"""HTTP-contract tests for the FastAPI headless API.

What is covered
---------------
* Health/readiness behaviour, including the "models not loaded yet" 503.
* Application lifespan: runtime is created on startup and released on shutdown.
* NDJSON streaming for ``/transcribe`` and ``/summarize`` (event shape, order,
  parameter forwarding and in-band error reporting).
* The ``/qa`` endpoint: success, empty retrieval, parameter forwarding and
  error mapping to HTTP status codes.
* Request validation (422), CORS behaviour and the OpenAPI schema.

Isolation
---------
No model, database, network or GPU is used. The runtime is replaced through
FastAPI's dependency-override mechanism, and every pipeline function imported
by ``api`` is patched at ``api.<name>``. The tests therefore verify the API
layer only: validation, wiring, response shapes and error handling.

Run with::

    pytest tests/test_api.py -v
"""
from __future__ import annotations

import json
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api import app, get_runtime
from app import HybridDoc, SourceRef, SttUpdate, SummaryUpdate, TranscriptSegment

VIDEO_ID = "test12345AB"
VIDEO_URL = f"https://youtube.com/watch?v={VIDEO_ID}"
ALLOWED_ORIGIN = "http://localhost:3000"
FOREIGN_ORIGIN = "https://evil.example"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def parse_ndjson(response) -> List[Dict[str, Any]]:
    """Decode an NDJSON response body into a list of event dictionaries."""
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def stt_ready(text: str = "Hello world.") -> SttUpdate:
    """Final STT update carrying a one-segment transcript."""
    segment = TranscriptSegment(0, 0.0, 2.5, text)
    return SttUpdate("Ready", text, [segment], 100)


def iter_of(items):
    """Return a side-effect factory that yields a fresh iterator per call."""
    return lambda *args, **kwargs: iter(items)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def runtime() -> MagicMock:
    """Fake ``RuntimeDeps`` with just the attributes the API touches."""
    rt = MagicMock(name="runtime")
    rt.embeddings = MagicMock()
    rt.llm = MagicMock()
    rt.qa_chain = MagicMock()
    return rt


@pytest.fixture
def client(runtime):
    """TestClient whose ``get_runtime`` dependency returns the fake runtime.

    The lifespan is deliberately not triggered (no ``with`` block), so no real
    models or database are initialized.
    """
    app.dependency_overrides[get_runtime] = lambda: runtime
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def unready_client():
    """TestClient with no runtime loaded, simulating a server still starting up."""
    app.dependency_overrides.clear()
    app.state.runtime = None
    return TestClient(app)


@pytest.fixture
def qa_pipeline():
    """Patch every pipeline function used by ``POST /qa`` with sane defaults.

    Returns a namespace of the mocks so individual tests can override return
    values or inspect how they were called.
    """
    names = [
        "fetch_transcript_from_stt_stream",
        "get_or_create_chunks",
        "get_or_create_vector_store",
        "hybrid_search",
        "build_context_with_sources",
        "get_prompt_template",
        "run_llm_dynamic",
        "render_clickable_answer",
        "estimate_tokens",
    ]
    with ExitStack() as stack:
        m = {n: stack.enter_context(patch(f"api.{n}")) for n in names}

        m["fetch_transcript_from_stt_stream"].side_effect = iter_of([stt_ready("AI safety.")])
        doc = HybridDoc(
            "AI safety.",
            {
                "start": 0.0, "end": 4.0, "chunk_id": 0, "video_id": VIDEO_ID,
                "segment_ids": [0], "hybrid_score": 0.92,
            },
        )
        m["hybrid_search"].return_value = ([doc], None)
        source = SourceRef(
            0.0, 4.0, "00:00:00 - 00:00:04",
            f"https://youtube.com/watch?v={VIDEO_ID}&t=0s", 0, "AI safety.",
        )
        m["build_context_with_sources"].return_value = (
            f"[S1] (Video: {VIDEO_ID}) AI safety.", {"S1": source},
        )
        m["get_prompt_template"].return_value = "default {context} {question} {chat_history}"
        m["run_llm_dynamic"].return_value = "Discusses AI safety [S1]."
        m["render_clickable_answer"].return_value = "Discusses AI safety [00:00:00 - 00:00:04](url)."
        m["estimate_tokens"].return_value = 42
        m["doc"] = doc
        yield SimpleNamespace(**m)


# --------------------------------------------------------------------------- #
# Lifecycle and health
# --------------------------------------------------------------------------- #

class TestLifecycle:
    def test_lifespan_loads_runtime_and_releases_it(self, runtime):
        """Startup builds the runtime once; shutdown clears it.

        Guards against leaking heavy models between server runs and verifies
        the database and paths are prepared before the runtime is built.
        """
        with patch("api.PATHS") as paths, patch("api.init_db") as init_db, \
                patch("api.build_runtime", return_value=runtime) as build:
            with TestClient(app):
                assert app.state.runtime is runtime
            assert app.state.runtime is None

        paths.ensure.assert_called_once()
        init_db.assert_called_once()
        build.assert_called_once()


class TestHealth:
    def test_reports_ready_and_configured_models(self, client):
        """A loaded runtime yields 200 and echoes the configured model names."""
        with patch("api.CFG") as cfg:
            cfg.whisper_model_size = "small"
            cfg.llm_model = "llama3.1:8b-instruct-q8_0"
            response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "models_loaded": True,
            "vector_db": "qdrant",
            "whisper_model": "small",
            "llm_model": "llama3.1:8b-instruct-q8_0",
        }

    def test_returns_503_before_runtime_is_loaded(self, unready_client):
        """While models are loading, readiness probes get 503 instead of an error."""
        response = unready_client.get("/health")

        assert response.status_code == 503
        assert "not initialized" in response.json()["detail"].lower()

    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("post", "/transcribe", {"video_url": VIDEO_URL}),
            ("post", "/summarize", {"video_url": VIDEO_URL}),
            ("post", "/qa", {"video_url": VIDEO_URL, "question": "Why?"}),
        ],
    )
    def test_pipeline_endpoints_return_503_without_runtime(
        self, unready_client, method, path, body
    ):
        """Every pipeline endpoint refuses work until the runtime is available."""
        response = getattr(unready_client, method)(path, json=body)

        assert response.status_code == 503


# --------------------------------------------------------------------------- #
# POST /transcribe
# --------------------------------------------------------------------------- #

class TestTranscribe:
    def test_streams_progress_then_final_transcript(self, client):
        """Progress events precede a final event holding transcript and segments.

        Clients can drive a progress bar from every line and read the result
        from the last one.
        """
        updates = [SttUpdate("Downloading...", None, None, 10), stt_ready("Hello world.")]

        with patch("api.fetch_transcript_from_stt_stream", side_effect=iter_of(updates)):
            response = client.post("/transcribe", json={"video_url": VIDEO_URL})

        events = parse_ndjson(response)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/x-ndjson")
        assert [e["progress"] for e in events] == [10, 100]
        assert all(e["stage"] == "stt" for e in events)
        assert "transcript" not in events[0]
        assert events[-1]["transcript"] == "Hello world."
        assert events[-1]["segments"][0]["text"] == "Hello world."

    def test_pipeline_failure_is_reported_in_band_without_leaking_details(self, client):
        """Errors become an ``error`` event with a generic message.

        After streaming starts the HTTP status cannot change, so failures are
        reported in-band; internal details (paths, stack traces) must not reach
        the client.
        """
        failure = RuntimeError("secret /tmp/cache/path exploded")

        with patch("api.fetch_transcript_from_stt_stream", side_effect=failure):
            response = client.post("/transcribe", json={"video_url": VIDEO_URL})

        events = parse_ndjson(response)
        assert response.status_code == 200
        assert events == [{"stage": "stt", "error": "Transcription failed.", "progress": 0}]
        assert "secret" not in response.text

    def test_rejects_invalid_url_before_streaming(self, client):
        """A non-YouTube URL gets 422 and never reaches the expensive pipeline."""
        with patch("api.fetch_transcript_from_stt_stream") as pipeline:
            response = client.post("/transcribe", json={"video_url": "https://example.com/x"})

        assert response.status_code == 422
        assert response.json()["detail"] == "Invalid YouTube URL."
        pipeline.assert_not_called()


# --------------------------------------------------------------------------- #
# POST /summarize
# --------------------------------------------------------------------------- #

class TestSummarize:
    def test_streams_stt_events_then_summary_events(self, client):
        """Transcription events come first, then summary events ending with the text."""
        summary_updates = [
            SummaryUpdate("Generating...", None, 30),
            SummaryUpdate("Done.", "Uses qubits.", 100),
        ]

        with patch("api.fetch_transcript_from_stt_stream", side_effect=iter_of([stt_ready("Quantum basics.")])), \
                patch("api.summarize_transcript_stream", side_effect=iter_of(summary_updates)):
            response = client.post("/summarize", json={"video_url": VIDEO_URL})

        events = parse_ndjson(response)
        stages = [e["stage"] for e in events]
        assert response.status_code == 200
        assert stages == ["stt", "summary", "summary"]
        assert "summary" not in events[1]
        assert events[-1]["summary"] == "Uses qubits."
        assert events[-1]["progress"] == 100

    def test_forwards_prompt_override_to_summarizer(self, client):
        """A custom prompt from the request reaches the summarization step."""
        override = "Summarize in one line: {transcript}"

        with patch("api.fetch_transcript_from_stt_stream", side_effect=iter_of([stt_ready()])), \
                patch("api.summarize_transcript_stream", side_effect=iter_of([])) as summarizer:
            client.post("/summarize", json={"video_url": VIDEO_URL, "prompt_override": override})

        assert summarizer.call_args.args[2] == override

    def test_missing_transcript_reports_error_and_skips_summary(self, client):
        """If transcription yields nothing, the stream reports it and stops."""
        no_result = [SttUpdate("Failed", None, None, 10)]

        with patch("api.fetch_transcript_from_stt_stream", side_effect=iter_of(no_result)), \
                patch("api.summarize_transcript_stream") as summarizer:
            response = client.post("/summarize", json={"video_url": VIDEO_URL})

        events = parse_ndjson(response)
        assert events[-1] == {"stage": "stt", "error": "Failed to fetch transcript.", "progress": 0}
        summarizer.assert_not_called()

    def test_summarizer_failure_is_reported_in_band(self, client):
        """An exception during summarization becomes a generic ``pipeline`` error."""
        with patch("api.fetch_transcript_from_stt_stream", side_effect=iter_of([stt_ready()])), \
                patch("api.summarize_transcript_stream", side_effect=RuntimeError("secret boom")):
            response = client.post("/summarize", json={"video_url": VIDEO_URL})

        assert parse_ndjson(response)[-1] == {"stage": "pipeline", "error": "Summarization failed."}
        assert "secret" not in response.text

    def test_rejects_invalid_url(self, client):
        """Invalid URLs are rejected with 422 before any streaming starts."""
        response = client.post("/summarize", json={"video_url": "not a url"})

        assert response.status_code == 422


# --------------------------------------------------------------------------- #
# POST /qa
# --------------------------------------------------------------------------- #

class TestQA:
    def test_returns_answer_sources_scores_and_token_count(self, client, qa_pipeline):
        """A successful request returns the full ``QAResponse`` contract."""
        response = client.post("/qa", json={"video_url": VIDEO_URL, "question": "Topic?", "top_k": 4})

        body = response.json()
        assert response.status_code == 200
        assert "AI safety" in body["answer"]
        assert body["context_tokens"] == 42
        assert body["hybrid_scores"] == [0.92]
        assert body["sources"] == [{
            "start": 0.0, "end": 4.0, "label": "00:00:00 - 00:00:04",
            "url": f"https://youtube.com/watch?v={VIDEO_ID}&t=0s",
            "chunk_id": 0, "text": "AI safety.",
        }]

    def test_forwards_question_and_top_k_to_retrieval(self, client, qa_pipeline, runtime):
        """Retrieval receives the user's question, requested ``top_k`` and embeddings."""
        client.post("/qa", json={"video_url": VIDEO_URL, "question": "Topic?", "top_k": 7})

        kwargs = qa_pipeline.hybrid_search.call_args.kwargs
        assert kwargs["question"] == "Topic?"
        assert kwargs["top_k"] == 7
        assert kwargs["embeddings"] is runtime.embeddings

    def test_llm_receives_context_question_and_no_chat_history(self, client, qa_pipeline, runtime):
        """The endpoint is stateless: the prompt gets the context and "None" history."""
        client.post("/qa", json={"video_url": VIDEO_URL, "question": "Topic?"})

        llm, template, variables = qa_pipeline.run_llm_dynamic.call_args.args
        assert llm is runtime.llm
        assert template == "default {context} {question} {chat_history}"
        assert variables == {
            "context": f"[S1] (Video: {VIDEO_ID}) AI safety.",
            "question": "Topic?",
            "chat_history": "None",
        }

    def test_prompt_override_replaces_default_template(self, client, qa_pipeline):
        """A custom prompt from the request is used instead of the built-in one."""
        override = "Answer briefly: {context} {question} {chat_history}"

        client.post("/qa", json={"video_url": VIDEO_URL, "question": "Topic?", "prompt_override": override})

        assert qa_pipeline.run_llm_dynamic.call_args.args[1] == override

    def test_no_retrieved_evidence_returns_fallback_without_calling_llm(self, client, qa_pipeline):
        """With no matching chunks the API answers honestly and skips the LLM."""
        qa_pipeline.hybrid_search.return_value = ([], None)

        response = client.post("/qa", json={"video_url": VIDEO_URL, "question": "Unknown?"})

        body = response.json()
        assert response.status_code == 200
        assert "couldn't find relevant transcript evidence" in body["answer"]
        assert body["sources"] == [] and body["hybrid_scores"] == []
        assert body["context_tokens"] == 0
        qa_pipeline.run_llm_dynamic.assert_not_called()

    def test_missing_transcript_returns_400(self, client, qa_pipeline):
        """If no transcript can be obtained the client gets a 400, not a 500."""
        qa_pipeline.fetch_transcript_from_stt_stream.side_effect = iter_of(
            [SttUpdate("Failed", None, None, 10)]
        )

        response = client.post("/qa", json={"video_url": VIDEO_URL, "question": "Topic?"})

        assert response.status_code == 400
        assert "transcript" in response.json()["detail"].lower()

    def test_unexpected_failure_returns_500_without_leaking_details(self, client, qa_pipeline):
        """Internal errors map to a generic 500; details stay in the server log."""
        qa_pipeline.hybrid_search.side_effect = RuntimeError("secret index corrupted")

        response = client.post("/qa", json={"video_url": VIDEO_URL, "question": "Topic?"})

        assert response.status_code == 500
        assert response.json()["detail"] == "Answer generation failed."
        assert "secret" not in response.text


# --------------------------------------------------------------------------- #
# Request validation
# --------------------------------------------------------------------------- #

class TestValidation:
    def test_missing_question_is_reported_with_field_location(self, client):
        """Pydantic points to the missing field so API clients can fix the request."""
        response = client.post("/qa", json={"video_url": VIDEO_URL})

        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", "question"]

    @pytest.mark.parametrize(
        "payload",
        [
            {"video_url": VIDEO_URL, "question": ""},
            {"video_url": VIDEO_URL, "question": "q" * 2_001},
            {"video_url": VIDEO_URL, "question": "ok", "top_k": 0},
            {"video_url": VIDEO_URL, "question": "ok", "top_k": 11},
            {"video_url": "", "question": "ok"},
            {"question": "ok"},
        ],
        ids=["empty-question", "too-long-question", "top_k-low", "top_k-high",
             "empty-url", "missing-url"],
    )
    def test_rejects_out_of_contract_bodies(self, client, payload):
        """Bounds on question length, ``top_k`` and the URL are enforced."""
        assert client.post("/qa", json=payload).status_code == 422

    def test_rejects_non_youtube_url_with_clear_message(self, client):
        """Semantic URL validation yields 422 with a human-readable reason."""
        response = client.post("/qa", json={"video_url": "https://example.com/x", "question": "Hi?"})

        assert response.status_code == 422
        assert response.json()["detail"] == "Invalid YouTube URL."


# --------------------------------------------------------------------------- #
# Cross-cutting behaviour
# --------------------------------------------------------------------------- #

class TestCors:
    @staticmethod
    def preflight(client, origin: str):
        return client.options(
            "/qa",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    def test_allowed_origin_receives_cors_header(self, client):
        """Local development origins can call the API from a browser."""
        response = self.preflight(client, ALLOWED_ORIGIN)

        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN

    def test_unknown_origin_is_not_allowed(self, client):
        """Arbitrary origins get no CORS grant (no wildcard)."""
        response = self.preflight(client, FOREIGN_ORIGIN)

        assert "access-control-allow-origin" not in response.headers


class TestOpenApi:
    def test_schema_documents_all_public_endpoints(self, client):
        """The generated OpenAPI document lists every endpoint of the API."""
        schema = client.get("/openapi.json").json()

        assert {"/health", "/transcribe", "/summarize", "/qa"} <= set(schema["paths"])
        assert schema["info"]["title"] == "YouTube STT Summarizer API"


# --------------------------------------------------------------------------- #
# Integration (opt-in)
# --------------------------------------------------------------------------- #

@pytest.mark.integration
def test_health_with_real_runtime():
    """Smoke test: the real lifespan loads actual models and ``/health`` is ready.

    Requires a running Ollama server with the configured models. Excluded from
    the default run; execute with ``pytest -m integration``.
    """
    with TestClient(app) as live_client:
        assert live_client.get("/health").status_code == 200