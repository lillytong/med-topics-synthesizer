import pytest
from pipeline.harmonizer import harmonize, UnifiedPost


def _raw(**kwargs) -> dict:
    defaults = dict(
        post_id="abc123",
        source="reddit",
        community="oncology",
        title="Checkpoint inhibitor toxicity management",
        body="When do you hold vs permanently discontinue pembrolizumab for grade 2 colitis?",
        author_hash="deadbeef0001",
        timestamp="2024-06-15T12:00:00Z",
        score=88,
        comment_count=22,
        url="https://reddit.com/r/oncology/abc123",
        flair="Clinical Question",
        top_comments=[{"body": "We hold at grade 2", "score": 30}],
    )
    defaults.update(kwargs)
    return defaults


class TestHarmonize:
    def test_full_record(self):
        posts = harmonize([_raw()])
        assert len(posts) == 1
        p = posts[0]
        assert isinstance(p, UnifiedPost)
        assert p.post_id == "abc123"
        assert p.score == 88
        assert p.comment_count == 22
        assert len(p.top_comments) == 1
        assert p.top_comments[0]["body"] == "We hold at grade 2"

    def test_missing_optional_fields_get_defaults(self):
        posts = harmonize([{"post_id": "xyz", "source": "reddit", "community": "nephrology"}])
        p = posts[0]
        assert p.title == ""
        assert p.body == ""
        assert p.score == 0
        assert p.comment_count == 0
        assert p.url == ""
        assert p.flair == ""
        assert p.top_comments == []
        assert p.author_hash == ""
        assert p.timestamp == ""

    def test_multiple_records_preserves_order(self):
        raw = [_raw(post_id=f"p{i}", score=i) for i in range(5)]
        posts = harmonize(raw)
        assert len(posts) == 5
        assert [p.post_id for p in posts] == [f"p{i}" for i in range(5)]
        assert [p.score for p in posts] == list(range(5))

    def test_empty_input_returns_empty(self):
        assert harmonize([]) == []

    def test_preserves_top_comments_list(self):
        comments = [{"body": f"comment {i}", "score": i * 10} for i in range(3)]
        posts = harmonize([_raw(top_comments=comments)])
        assert posts[0].top_comments == comments
