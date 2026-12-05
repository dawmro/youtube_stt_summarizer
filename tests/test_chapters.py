"""Unit tests for chapter-response parsing and validation.

`parse_chapter_response` is the trust boundary between LLM output and the
application. These tests pin down its contract:

* Only the ``{"chapters": [{"title", "end_idx"}, ...]}`` format is accepted.
* Chapter start times are derived from the previous ``end_idx``, never
  supplied by the model.
* Chapters must cover every segment exactly once, in order.
* Malformed output raises ``ValueError`` so the caller can retry with feedback.

The tests are pure and deterministic: no LLM, database or network is used.
"""

import json
from typing import Any, List

import pytest

from app import TranscriptSegment, parse_chapter_response

SEGMENT_COUNT = 9
SEGMENT_DURATION = 10.0
LAST_IDX = SEGMENT_COUNT - 1


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #

@pytest.fixture
def segments() -> List[TranscriptSegment]:
    """Nine contiguous 10-second segments covering 0s-90s."""
    return [
        TranscriptSegment(
            segment_id=i,
            start=i * SEGMENT_DURATION,
            end=(i + 1) * SEGMENT_DURATION,
            text=f"Transcript segment {i}",
        )
        for i in range(SEGMENT_COUNT)
    ]


def make_raw(chapters: Any) -> str:
    """Serialize chapters in the response format the LLM must produce."""
    return json.dumps({"chapters": chapters})


def chapter(title: str = "Topic", end_idx: Any = LAST_IDX) -> dict:
    """Build a single chapter entry with sensible defaults."""
    return {"title": title, "end_idx": end_idx}


# --------------------------------------------------------------------------- #
# Valid responses
# --------------------------------------------------------------------------- #

class TestValidResponses:
    def test_derives_start_and_end_times_from_indices(self, segments):
        """Timestamps come from segment data, not from the model.

        Each chapter starts where the previous one ended (end_idx + 1) and
        ends at the end time of its own end_idx segment, so times are always
        accurate and contiguous.
        """
        raw = make_raw([
            chapter("Introduction", 1),
            chapter("Technical Discussion", 5),
            chapter("Conclusion", 8),
        ])

        chapters = parse_chapter_response(raw, segments)

        assert [c["title"] for c in chapters] == [
            "Introduction", "Technical Discussion", "Conclusion",
        ]
        assert [(c["start"], c["end"]) for c in chapters] == [
            (0.0, 20.0), (20.0, 60.0), (60.0, 90.0),
        ]

    def test_chapters_are_contiguous_and_cover_full_range(self, segments):
        """Adjacent chapters leave no gaps or overlaps.

        Guards the core invariant behind the generated chapter list: the
        first chapter starts at the first segment, the last ends at the last
        segment, and every boundary is shared.
        """
        raw = make_raw([chapter("A", 2), chapter("B", 3), chapter("C", 8)])

        chapters = parse_chapter_response(raw, segments)

        assert chapters[0]["start"] == segments[0].start
        assert chapters[-1]["end"] == segments[-1].end
        for previous, current in zip(chapters, chapters[1:]):
            assert current["start"] == previous["end"]

    def test_single_chapter_may_span_all_segments(self, segments):
        """One chapter covering the whole range is valid.

        A short or single-topic video should not be forced into artificial
        chapters.
        """
        chapters = parse_chapter_response(make_raw([chapter("Full talk")]), segments)

        assert chapters == [{"title": "Full talk", "start": 0.0, "end": 90.0}]

    def test_one_segment_per_chapter(self, segments):
        """The finest granularity (one chapter per segment) is accepted.

        Exercises the boundary where every end_idx equals its start index.
        """
        raw = make_raw([chapter(f"Part {i}", i) for i in range(SEGMENT_COUNT)])

        chapters = parse_chapter_response(raw, segments)

        assert len(chapters) == SEGMENT_COUNT
        assert all(c["end"] - c["start"] == SEGMENT_DURATION for c in chapters)

    def test_title_whitespace_is_normalized(self, segments):
        """Extra whitespace in LLM titles is collapsed.

        Keeps titles clean in the UI and makes the later duplicate-title
        merge reliable.
        """
        chapters = parse_chapter_response(
            make_raw([chapter("  Intro \n  to   Topic  ")]), segments
        )

        assert chapters[0]["title"] == "Intro to Topic"

    def test_markdown_code_fence_is_tolerated(self, segments):
        """JSON wrapped in a Markdown code fence is still parsed.

        Some models add fences despite instructions; stripping them avoids
        needless retries without loosening any structural validation.
        """
        raw = "```json\n" + make_raw([chapter("Intro")]) + "\n```"

        chapters = parse_chapter_response(raw, segments)

        assert chapters[0]["title"] == "Intro"

    def test_numeric_string_index_is_accepted(self, segments):
        """A digit-only string such as "8" is accepted as an index.

        Models sometimes quote integers; the shared index parser coerces them.
        """
        chapters = parse_chapter_response(make_raw([chapter("Intro", "8")]), segments)

        assert chapters[0]["end"] == 90.0

    def test_empty_segment_list_returns_empty_result(self):
        """With no segments there is nothing to validate, so the result is empty."""
        assert parse_chapter_response("not even json", []) == []


# --------------------------------------------------------------------------- #
# Coverage and ordering rules
# --------------------------------------------------------------------------- #

class TestCoverageAndOrdering:
    def test_rejects_incomplete_coverage(self, segments):
        """The final chapter must end at the last segment.

        Otherwise the tail of the video would silently have no chapter.
        """
        raw = make_raw([chapter("Introduction", 2), chapter("Discussion", 6)])

        with pytest.raises(ValueError, match="Incomplete coverage"):
            parse_chapter_response(raw, segments)

    def test_rejects_decreasing_end_index(self, segments):
        """end_idx must never move backwards.

        A decreasing value would produce overlapping chapters and negative
        durations.
        """
        raw = make_raw([
            chapter("Introduction", 4),
            chapter("Discussion", 2),
            chapter("Conclusion", 8),
        ])

        with pytest.raises(ValueError, match="first valid index"):
            parse_chapter_response(raw, segments)

    def test_rejects_repeated_end_index(self, segments):
        """Two chapters cannot end at the same index.

        The second would be empty, which breaks the guarantee that each
        chapter owns at least one segment.
        """
        raw = make_raw([chapter("A", 3), chapter("B", 3), chapter("C", 8)])

        with pytest.raises(ValueError, match="first valid index"):
            parse_chapter_response(raw, segments)

    def test_rejects_index_beyond_last_segment(self, segments):
        """An end_idx equal to the segment count is out of range.

        Valid indices are 0..N-1. This off-by-one is a common LLM error and
        would otherwise raise IndexError when timestamps are derived.
        """
        raw = make_raw([chapter("Introduction", SEGMENT_COUNT)])

        with pytest.raises(ValueError, match="last valid index"):
            parse_chapter_response(raw, segments)


# --------------------------------------------------------------------------- #
# Schema validation
# --------------------------------------------------------------------------- #

class TestSchemaValidation:
    def test_rejects_legacy_array_format(self, segments):
        """A bare JSON array is no longer a supported response format.

        Only the single documented format is accepted, which keeps the
        parser and the prompt consistent.
        """
        raw = json.dumps([chapter("Introduction")])

        with pytest.raises(ValueError, match="exactly one"):
            parse_chapter_response(raw, segments)

    def test_rejects_extra_top_level_properties(self, segments):
        """The response object may contain only the "chapters" key.

        Prevents the model from smuggling in unvalidated fields.
        """
        raw = json.dumps({"chapters": [chapter()], "notes": "extra"})

        with pytest.raises(ValueError, match="exactly one"):
            parse_chapter_response(raw, segments)

    def test_rejects_old_schema_with_start_idx(self, segments):
        """Chapters containing start_idx are rejected.

        Starts are derived by the application; accepting a model-supplied
        start would allow gaps and overlaps.
        """
        raw = make_raw([{"title": "Introduction", "start_idx": 0, "end_idx": 8}])

        with pytest.raises(ValueError, match=r"exactly .*title.* and .*end_idx"):
            parse_chapter_response(raw, segments)

    def test_rejects_missing_end_idx(self, segments):
        """Every chapter must include end_idx."""
        raw = make_raw([{"title": "Introduction"}])

        with pytest.raises(ValueError, match=r"exactly .*title.* and .*end_idx"):
            parse_chapter_response(raw, segments)

    @pytest.mark.parametrize("chapters", [[], "chapters", None, {}])
    def test_rejects_empty_or_non_list_chapters(self, segments, chapters):
        """The chapters value must be a non-empty JSON array."""
        with pytest.raises(ValueError, match="non-empty"):
            parse_chapter_response(make_raw(chapters), segments)

    @pytest.mark.parametrize("title", ["", "   ", None, 42, ["Intro"]])
    def test_rejects_invalid_titles(self, segments, title):
        """Titles must be non-blank strings.

        Blank or non-string titles would render as empty chapter entries.
        """
        with pytest.raises(ValueError, match="invalid title"):
            parse_chapter_response(make_raw([chapter(title)]), segments)

    @pytest.mark.parametrize("end_idx", [True, 3.5, None, -1, "-1", "abc", [8]])
    def test_rejects_invalid_index_types_and_values(self, segments, end_idx):
        """end_idx must be a non-negative integer.

        Booleans, floats, nulls, negatives and non-numeric strings are all
        rejected explicitly rather than coerced.
        """
        with pytest.raises(ValueError, match="non-negative integer|cannot be negative"):
            parse_chapter_response(make_raw([chapter("Intro", end_idx)]), segments)


# --------------------------------------------------------------------------- #
# Malformed raw responses
# --------------------------------------------------------------------------- #

class TestMalformedResponses:
    @pytest.mark.parametrize("raw", ["", "   \n"])
    def test_rejects_blank_response(self, segments, raw):
        """An empty LLM response raises a clear error so the caller can retry."""
        with pytest.raises(ValueError, match="empty or invalid"):
            parse_chapter_response(raw, segments)

    def test_rejects_non_string_response(self, segments):
        """Non-string payloads are rejected before any JSON parsing."""
        with pytest.raises(ValueError, match="empty or invalid"):
            parse_chapter_response({"chapters": []}, segments)  # type: ignore[arg-type]

    def test_rejects_invalid_json(self, segments):
        """Invalid JSON surfaces as ValueError.

        json.JSONDecodeError subclasses ValueError, so the generation loop's
        single ``except (TypeError, ValueError)`` handles it and retries.
        """
        with pytest.raises(ValueError):
            parse_chapter_response('{"chapters": [', segments)