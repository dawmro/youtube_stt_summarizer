"""Unit tests for pure utilities, data models, chunking, rendering and session state.

Scope
-----
These tests are isolated and deterministic. They require no network, GPU,
Ollama server, Whisper model or database:

* URL and video-id parsing (including security-relevant rejections)
* Time and URL formatting helpers
* Cache-key hashing
* Dataclass (de)serialization round-trips
* Retrieval chunk construction (embeddings are mocked)
* Q&A context building and clickable-citation rendering
* ``SessionState`` transitions

Run with::

    pytest tests/test_app.py -v
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

# Make ``app`` importable when pytest is started from any directory.
# (Alternative: set ``pythonpath = .`` in pytest.ini and remove this line.)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402

VIDEO_ID = "dQw4w9WgXcQ"
WATCH_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"


# --------------------------------------------------------------------------- #
# Shared fixtures and factories
# --------------------------------------------------------------------------- #

@pytest.fixture
def mock_embeddings() -> MagicMock:
    """Embedding client returning constant 768-d vectors, so no model is needed."""
    emb = MagicMock()
    emb.embed_documents.side_effect = lambda texts: [[0.1] * 768 for _ in texts]
    emb.embed_query.return_value = [0.1] * 768
    return emb


def make_segment_dict(
    segment_id: int = 0,
    start: float = 1.0,
    end: float = 5.0,
    text: str = "Hello world",
) -> Dict[str, Any]:
    """Build a serialized transcript segment, including one word timing."""
    return {
        "segment_id": segment_id,
        "start": start,
        "end": end,
        "text": text,
        "words": [{"word": "Hello", "start": 1.0, "end": 1.5, "probability": 0.99}],
    }


def make_segments(texts: List[str], offset: float = 0.0) -> List[app.TranscriptSegment]:
    """Build contiguous one-second segments, one per supplied text."""
    return [
        app.TranscriptSegment(
            segment_id=i, start=offset + i, end=offset + i + 1.0, text=text
        )
        for i, text in enumerate(texts)
    ]


def make_doc(start, end, text, chunk_id=0, video_id="vid123") -> MagicMock:
    """Build a retrieval-document stand-in with the metadata the app reads."""
    doc = MagicMock()
    doc.metadata = {
        "start": start, "end": end, "chunk_id": chunk_id, "video_id": video_id,
    }
    doc.page_content = text
    return doc


# =========================================================================== #
# 1. URL and video-id utilities
# =========================================================================== #

class TestGetVideoId:
    @pytest.mark.parametrize(
        "url",
        [
            WATCH_URL,
            f"https://youtu.be/{VIDEO_ID}",
            f"https://www.youtube.com/shorts/{VIDEO_ID}",
            f"https://www.youtube.com/embed/{VIDEO_ID}",
            f"https://www.youtube.com/live/{VIDEO_ID}",
            f"https://m.youtube.com/watch?v={VIDEO_ID}",
            f"{WATCH_URL}&list=PL123&t=42s",
        ],
        ids=["watch", "youtu.be", "shorts", "embed", "live", "mobile", "extra-params"],
    )
    def test_extracts_id_from_supported_formats(self, url):
        """Every documented YouTube URL shape resolves to the same video ID.

        Extra query parameters (playlist, timestamp) must not affect the result.
        """
        assert app.get_video_id(url) == VIDEO_ID

    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/not-a-video",
            f"https://evil.com/watch?v={VIDEO_ID}",
            f"ftp://www.youtube.com/watch?v={VIDEO_ID}",
            f"https://user:pw@www.youtube.com/watch?v={VIDEO_ID}",
            f"https://www.youtube.com:8443/watch?v={VIDEO_ID}",
            "https://www.youtube.com/watch?v=tooShort",
            "https://www.youtube.com/watch?v=has/slash!!",
            "https://www.youtube.com/watch",
        ],
        ids=[
            "foreign-domain", "spoofed-query", "bad-scheme", "embedded-credentials",
            "unusual-port", "short-id", "invalid-chars", "missing-id",
        ],
    )
    def test_rejects_unsupported_or_unsafe_urls(self, url):
        """Non-YouTube hosts, odd schemes, credentials, ports and malformed IDs return None.

        Validating the host strictly keeps arbitrary URLs away from the
        downloader (yt-dlp).
        """
        assert app.get_video_id(url) is None

    @pytest.mark.parametrize("value", ["", "   ", None, 123])
    def test_non_url_input_returns_none(self, value):
        """Empty, blank and non-string input returns None instead of raising."""
        assert app.get_video_id(value) is None  # type: ignore[arg-type]


class TestRequireVideoId:
    def test_returns_id_for_valid_url(self):
        """The strict variant returns the ID unchanged for valid URLs."""
        assert app.require_video_id("https://youtu.be/abcdefghijk") == "abcdefghijk"

    def test_raises_for_invalid_url(self):
        """An invalid URL raises ValueError with a message the UI can display."""
        with pytest.raises(ValueError, match="Invalid YouTube URL"):
            app.require_video_id("https://example.com/foo")


# =========================================================================== #
# 2. Time and URL formatting
# =========================================================================== #

class TestSecondsToHhmmss:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0, "00:00:00"),
            (60, "00:01:00"),
            (3600, "01:00:00"),
            (3725, "01:02:05"),
            (90.9, "00:01:30"),
            (-5, "00:00:00"),
        ],
        ids=["zero", "one-minute", "one-hour", "mixed", "float-truncated", "negative-clamped"],
    )
    def test_formats_seconds(self, seconds, expected):
        """Seconds are rendered as zero-padded HH:MM:SS.

        Fractions are truncated, not rounded, and negative values clamp to
        zero so a bad timestamp can never produce a malformed label.
        """
        assert app.seconds_to_hhmmss(seconds) == expected

    def test_hours_beyond_a_day_are_not_wrapped(self):
        """Long recordings keep counting hours (e.g. 25h) rather than wrapping."""
        assert app.seconds_to_hhmmss(25 * 3600) == "25:00:00"


class TestBuildYoutubeTimeUrl:
    def test_builds_deep_link_with_truncated_seconds(self):
        """The link uses whole seconds, so 125.7s becomes t=125s."""
        assert (
            app.build_youtube_time_url("abc123", 125.7)
            == "https://www.youtube.com/watch?v=abc123&t=125s"
        )

    def test_negative_start_clamps_to_zero(self):
        """A negative start yields t=0s instead of an invalid link."""
        assert (
            app.build_youtube_time_url("abc123", -10)
            == "https://www.youtube.com/watch?v=abc123&t=0s"
        )


# =========================================================================== #
# 3. Hash functions (cache keys)
# =========================================================================== #

class TestHashing:
    def test_text_hash_is_deterministic(self):
        """Identical text always produces the same key, which cache hits need."""
        assert app.text_hash("hello") == app.text_hash("hello")

    def test_text_hash_differs_for_different_text(self):
        """Different transcripts must not share a cache key."""
        assert app.text_hash("hello") != app.text_hash("world")

    def test_text_hash_is_short_hex_digest(self):
        """Keys are 16 lowercase hex characters: compact and filename-safe."""
        assert re.fullmatch(r"[0-9a-f]{16}", app.text_hash("x"))

    def test_stable_hash_ignores_key_order(self):
        """Config dicts hash equally regardless of insertion order.

        This prevents spurious cache misses when the same settings are built
        in a different order.
        """
        assert app.stable_hash_obj({"a": 1, "b": 2}) == app.stable_hash_obj({"b": 2, "a": 1})

    def test_stable_hash_changes_when_value_changes(self):
        """Changing any config value changes the key, which invalidates stale caches."""
        assert app.stable_hash_obj({"model": "a"}) != app.stable_hash_obj({"model": "b"})


# =========================================================================== #
# 4. Data-model round-trips
# =========================================================================== #

class TestTranscriptSegment:
    def test_round_trip_preserves_fields(self):
        """from_dict -> to_dict keeps IDs, text and word timings intact."""
        data = app.TranscriptSegment.from_dict(make_segment_dict()).to_dict()

        assert data["segment_id"] == 0
        assert data["text"] == "Hello world"
        assert len(data["words"]) == 1
        assert data["words"][0]["probability"] == pytest.approx(0.99)

    def test_missing_words_defaults_to_empty_list(self):
        """Older cache records without word timings still load."""
        data = make_segment_dict()
        del data["words"]

        assert app.TranscriptSegment.from_dict(data).words == []

    def test_default_words_are_not_shared_between_instances(self):
        """Each segment gets its own words list (no shared mutable default)."""
        first = app.TranscriptSegment(segment_id=0, start=0.0, end=1.0, text="a")
        second = app.TranscriptSegment(segment_id=1, start=1.0, end=2.0, text="b")

        first.words.append(app.WordTiming(word="x", start=0.0, end=0.5, probability=1.0))

        assert second.words == []


class TestRetrievalChunk:
    def test_round_trip_preserves_segment_ids(self):
        """Chunk serialization keeps the segment IDs used for citations."""
        data = {"chunk_id": 0, "text": "txt", "start": 0.0, "end": 10.0, "segment_ids": [0, 1]}

        assert app.RetrievalChunk.from_dict(data).to_dict()["segment_ids"] == [0, 1]


# =========================================================================== #
# 5. Retrieval chunking
# =========================================================================== #

class TestBuildRetrievalChunks:
    def test_empty_input_returns_no_chunks(self, mock_embeddings):
        """No segments means no chunks (and no embedding calls required)."""
        assert app.build_retrieval_chunks([], mock_embeddings) == []

    def test_single_segment_becomes_single_chunk(self, mock_embeddings):
        """The minimal input yields one chunk carrying the segment text."""
        chunks = app.build_retrieval_chunks(make_segments(["Hi"]), mock_embeddings)

        assert len(chunks) == 1
        assert chunks[0].text == "Hi"

    def test_chunk_ids_are_sequential_from_zero(self, mock_embeddings):
        """Chunk IDs are 0..n-1 so they can be used as stable lookup keys."""
        texts = [f"s{i}" for i in range(5)]
        chunks = app.build_retrieval_chunks(make_segments(texts), mock_embeddings)

        assert [c.chunk_id for c in chunks] == list(range(len(chunks)))

    def test_chunks_preserve_time_order_and_bounds(self, mock_embeddings):
        """Chunks stay in transcript order and stay inside the source time range."""
        segments = make_segments([f"s{i}" for i in range(5)])
        chunks = app.build_retrieval_chunks(segments, mock_embeddings)

        starts = [c.start for c in chunks]
        assert starts == sorted(starts)
        assert chunks[0].start == segments[0].start
        assert chunks[-1].end <= segments[-1].end


# =========================================================================== #
# 6. Q&A context building and citation rendering
# =========================================================================== #

class TestBuildContextWithSources:
    def test_assigns_source_ids_and_video_prefix(self):
        """Each document gets an S<n> ID, and the context names its source video.

        The model can only cite IDs that exist in the lookup, which grounds
        answers in retrieved text.
        """
        docs = [make_doc(0.0, 10.0, "First chunk")]

        context, lookup = app.build_context_with_sources(docs, "vid123")

        assert "S1" in lookup
        assert "(Video: vid123)" in context
        assert "First chunk" in context

    def test_empty_documents_give_empty_context(self):
        """With nothing retrieved, both the context and the lookup are empty."""
        assert app.build_context_with_sources([], "v") == ("", {})


class TestRenderClickableAnswer:
    @staticmethod
    def lookup() -> Dict[str, app.SourceRef]:
        return {
            "S1": app.SourceRef(
                60.0, 90.0, "00:01:00 - 00:01:30",
                "https://youtube.com/watch?v=x&t=60s", 0, "txt",
            )
        }

    def test_known_citation_is_replaced_with_timestamp_link(self):
        """[S1] becomes a clickable timestamp, so users can jump to the evidence."""
        rendered = app.render_clickable_answer("See [S1].", self.lookup())

        assert "00:01:00 - 00:01:30" in rendered
        assert "[S1]" not in rendered

    def test_unknown_citation_is_left_untouched(self):
        """A hallucinated source ID is not silently turned into a fake link."""
        assert "[S99]" in app.render_clickable_answer("See [S99].", self.lookup())

    def test_references_section_is_appended(self):
        """Cited answers end with a References section listing their sources."""
        rendered = app.render_clickable_answer("Answer [S1].", self.lookup())

        assert "**References**" in rendered


# =========================================================================== #
# 7. SessionState transitions
# =========================================================================== #

class TestSessionState:
    def test_empty_session_needs_refresh(self):
        """A fresh session has no transcript, so the first request must fetch one."""
        assert app.SessionState().needs_transcript_refresh("https://youtu.be/abcdefghijk") is True

    def test_same_video_does_not_need_refresh(self):
        """Re-asking about the loaded video reuses the transcript (no re-download)."""
        state = app.SessionState(
            video_id="abcdefghijk", processed_transcript="txt", transcript_hash="h"
        )

        assert state.needs_transcript_refresh("https://youtu.be/abcdefghijk") is False

    def test_different_video_needs_refresh(self):
        """Switching to another video forces a new transcript fetch."""
        state = app.SessionState(
            video_id="abcdefghijk", processed_transcript="txt", transcript_hash="h"
        )

        assert state.needs_transcript_refresh("https://youtu.be/zzzzzzzzzzz") is True

    def test_set_transcript_resets_conversation_state(self):
        """Loading a transcript clears chat history and derived chunks.

        A new transcript starts a fresh conversation; stale history or chunks
        from the previous video must never leak into answers.
        """
        state = app.SessionState(
            chat_history=[{"role": "user", "content": "q"}], chunks=[MagicMock()]
        )

        state.set_transcript("https://youtu.be/abcdefghijk", "new txt", [])

        assert state.chat_history == []
        assert state.chunks is None

    def test_gradio_round_trip_preserves_state(self):
        """to_gradio -> from_gradio restores the session between UI callbacks."""
        state = app.SessionState(video_id="v1", processed_transcript="t", chat_history=[])

        restored = app.SessionState.from_gradio(state.to_gradio())

        assert restored.video_id == "v1"
        assert restored.processed_transcript == "t"
        assert restored.chat_history == []