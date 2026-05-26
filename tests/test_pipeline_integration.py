"""
Integration test: runs stages 2-5 of the pipeline (harmonize → prefilter →
llm_filter → synthesize) with all Anthropic API calls mocked.

Verifies that the modules are wired together correctly and that realistic
data flows through end-to-end without crashing.
"""

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from pipeline.harmonizer import harmonize
from pipeline.prefilter import prefilter
from pipeline.synthesizer import ThreadSummary


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RAW_POSTS = [
    {
        "post_id": f"p{i}",
        "source": "reddit",
        "community": "cardiology",
        "title": f"Managing resistant hypertension in CKD patients — case {i}",
        "body": (
            "Patient has stage 3b CKD with poorly controlled BP on lisinopril and "
            "amlodipine. Nephro says avoid spironolactone due to hyperkalemia risk. "
            "What are your go-to add-on agents in this scenario? Looking for "
            "evidence-based guidance or real-world experience from others."
        ),
        "author_hash": f"hash{i:03d}",
        "timestamp": "2025-01-15T10:00:00Z",
        "score": 50 + i * 10,
        "comment_count": 10 + i,
        "url": f"https://reddit.com/r/cardiology/p{i}",
        "flair": "Clinical Question",
        "top_comments": [],
    }
    for i in range(5)
] + [
    # These should be dropped by prefilter
    {
        "post_id": "noise1",
        "source": "reddit",
        "community": "cardiology",
        "title": "USMLE Step 1 cardio question",
        "body": "Can someone explain the Frank-Starling curve for step 1?",
        "author_hash": "noisehash",
        "timestamp": "2025-01-15T10:00:00Z",
        "score": 5,
        "comment_count": 2,
        "url": "https://reddit.com/r/cardiology/noise1",
        "flair": "",
        "top_comments": [],
    },
]


def _mock_filter_response(batch_size: int) -> MagicMock:
    """Return a mock Anthropic response marking all posts relevant."""
    decisions = [{"id": i + 1, "decision": "relevant"} for i in range(batch_size)]
    msg = MagicMock()
    msg.content = [MagicMock(text=json.dumps(decisions))]
    msg.usage = MagicMock(input_tokens=100, output_tokens=50)
    return msg


def _mock_synthesis_response(post_id: str) -> MagicMock:
    """Return a mock Anthropic response with a valid tool_use block."""
    tool_input = {
        "headline": f"Physicians lack clear guidance on antihypertensive add-ons in CKD ({post_id})",
        "clinical_problem": "Stage 3b CKD with uncontrolled hypertension, spironolactone contraindicated.",
        "key_findings": ["Step-therapy blocks first-line choices", "No consensus on second-line agents"],
        "unmet_need": "Evidence-based add-on antihypertensive protocol for CKD stage 3b+",
        "specialty_tags": ["nephrology", "cardiology"],
        "sentiment": "seeking_advice",
    }
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.input = tool_input

    msg = MagicMock()
    msg.content = [tool_block]
    msg.usage = MagicMock(input_tokens=300, output_tokens=150)
    return msg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    def test_harmonize_and_prefilter(self):
        posts = harmonize(RAW_POSTS)
        assert len(posts) == len(RAW_POSTS)

        kept, dropped = prefilter(posts)
        dropped_ids = {d["post_id"] for d in dropped}

        assert "noise1" in dropped_ids
        assert all(p.post_id != "noise1" for p in kept)
        assert len(kept) == 5

    def test_llm_filter_passes_all_relevant(self):
        from pipeline.filter import llm_filter

        posts = harmonize(RAW_POSTS)
        kept, _ = prefilter(posts)

        with patch("pipeline.filter._client") as mock_client:
            mock_client.messages.create.side_effect = lambda **kw: _mock_filter_response(
                len(kw["messages"][0]["content"].split("\n[")) - 1 or 1
            )
            # Simpler: just return a fixed-size response per batch
            mock_client.messages.create.return_value = _mock_filter_response(len(kept))

            result, dropped = llm_filter(kept)

        assert len(result) == len(kept)
        assert len(dropped) == 0

    def test_synthesizer_produces_thread_summaries(self):
        from pipeline.synthesizer import synthesize_all

        posts = harmonize(RAW_POSTS[:3])
        kept, _ = prefilter(posts)

        with patch("pipeline.synthesizer._client") as mock_client:
            async def fake_create(**kw):
                post_id = "unknown"
                for msg in kw.get("messages", []):
                    if isinstance(msg.get("content"), str) and "Subreddit:" in msg["content"]:
                        break
                return _mock_synthesis_response(post_id)

            mock_client.messages.create = fake_create
            summaries = asyncio.run(synthesize_all(kept))

        assert len(summaries) == len(kept)
        for s in summaries:
            assert isinstance(s, ThreadSummary)
            assert s.post_id in {p.post_id for p in kept}
            assert s.headline
            assert len(s.key_findings) >= 1
            assert s.sentiment in {"frustrated", "uncertain", "seeking_advice", "informational", "debating"}

    def test_full_pipeline_shape(self):
        """Smoke test: data shape is consistent from harmonize through synthesize."""
        from pipeline.synthesizer import synthesize_all

        posts = harmonize(RAW_POSTS)
        kept, dropped = prefilter(posts)

        with patch("pipeline.filter._client") as mock_filter, \
             patch("pipeline.synthesizer._client") as mock_synth:

            mock_filter.messages.create.return_value = _mock_filter_response(len(kept))

            async def fake_synth(**kw):
                return _mock_synthesis_response("any")
            mock_synth.messages.create = fake_synth

            from pipeline.filter import llm_filter
            filtered, _ = llm_filter(kept)
            summaries = asyncio.run(synthesize_all(filtered))

        assert len(summaries) == len(filtered)
        assert all(hasattr(s, "embedding") for s in summaries)
        # Embeddings not yet populated at this stage
        assert all(s.embedding == [] for s in summaries)
