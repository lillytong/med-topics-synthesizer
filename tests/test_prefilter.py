import pytest
from pipeline.harmonizer import UnifiedPost
from pipeline.prefilter import prefilter


def _make_post(**kwargs) -> UnifiedPost:
    defaults = dict(
        post_id="test1",
        source="reddit",
        community="cardiology",
        title="Managing refractory hypertension in CKD — which add-on agent do you prefer?",
        body=(
            "Patient has stage 3b CKD with poorly controlled BP on lisinopril and amlodipine. "
            "Nephro says avoid spironolactone due to hyperkalemia risk. "
            "What are your go-to add-on agents in this scenario? "
            "Looking for evidence-based guidance or real-world experience."
        ),
        author_hash="abc123",
        timestamp="2024-01-01T00:00:00Z",
        score=42,
        comment_count=15,
        url="https://reddit.com/r/cardiology/test1",
        flair="",
        top_comments=[],
    )
    defaults.update(kwargs)
    return UnifiedPost(**defaults)


def test_passes_normal_clinical_post():
    post = _make_post()
    kept, dropped = prefilter([post])
    assert len(kept) == 1
    assert len(dropped) == 0


def test_drops_deleted_with_short_title():
    post = _make_post(body="[deleted]", title="Hi there")
    kept, dropped = prefilter([post])
    assert len(kept) == 0
    assert "deleted" in dropped[0]["reason"]


def test_deleted_body_always_dropped():
    # "[deleted]" has 1 word — passes gate 1 (long title), fails gate 2 (link-only)
    post = _make_post(
        body="[deleted]",
        title="What is the current evidence for JAK inhibitors in refractory rheumatoid arthritis?",
    )
    kept, dropped = prefilter([post])
    assert len(kept) == 0
    assert "link-only" in dropped[0]["reason"]


def test_drops_link_only_body():
    post = _make_post(body="https://pubmed.ncbi.nlm.nih.gov/12345678/")
    kept, dropped = prefilter([post])
    assert len(kept) == 0
    assert "link-only" in dropped[0]["reason"]


def test_drops_humor_flair():
    post = _make_post(flair="Humor")
    kept, dropped = prefilter([post])
    assert len(kept) == 0
    assert "flair" in dropped[0]["reason"]


@pytest.mark.parametrize("title", [
    "USMLE Step 2 CK question about hyponatremia",
    "Step1 prep — struggling with cardio phys",
    "Match day results are in!",
    "rank list finalized, anxious",
    "[meme] when the attending asks you to present",
])
def test_drops_blocked_title_keywords(title: str):
    post = _make_post(title=title)
    kept, dropped = prefilter([post])
    assert len(kept) == 0, f"Expected post with title {title!r} to be dropped"


def test_drops_short_body_and_short_title():
    # Body needs >= 10 words to pass link-only check, but < 30 to fail length check
    body = "This patient had elevated troponins but normal ECG findings initially"
    post = _make_post(body=body, title="Help me")
    kept, dropped = prefilter([post])
    assert len(kept) == 0
    assert "too short" in dropped[0]["reason"]


def test_empty_input_returns_empty():
    kept, dropped = prefilter([])
    assert kept == []
    assert dropped == []


def test_multiple_posts_mixed():
    good = _make_post(post_id="good")
    bad = _make_post(post_id="bad", flair="Humor")
    kept, dropped = prefilter([good, bad])
    assert len(kept) == 1
    assert kept[0].post_id == "good"
    assert len(dropped) == 1
    assert dropped[0]["post_id"] == "bad"
