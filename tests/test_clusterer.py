import pytest
from pipeline.clusterer import ClusterResult, _dominant_sentiment, _top_unmet_needs


class TestDominantSentiment:
    def test_most_common_wins(self):
        assert _dominant_sentiment(["frustrated", "frustrated", "uncertain"]) == "frustrated"

    def test_single_value(self):
        assert _dominant_sentiment(["informational"]) == "informational"

    def test_tie_returns_one_of_them(self):
        # Counter.most_common is stable for ties — just assert it returns a valid value
        result = _dominant_sentiment(["frustrated", "uncertain"])
        assert result in ("frustrated", "uncertain")

    def test_empty_list_returns_unknown(self):
        assert _dominant_sentiment([]) == "unknown"

    def test_all_empty_strings(self):
        # Empty strings are valid Counter keys; most_common picks ""
        result = _dominant_sentiment(["", ""])
        assert result == ""


class TestTopUnmetNeeds:
    def test_filters_none_identified(self):
        needs = ["none identified", "Better dosing tools", "none", "Real-time PCR guidance"]
        result = _top_unmet_needs(needs)
        assert "none identified" not in result
        assert "none" not in result
        assert "Better dosing tools" in result

    def test_case_insensitive_filter(self):
        needs = ["None Identified", "N/A", "Useful tool"]
        result = _top_unmet_needs(needs)
        assert result == ["Useful tool"]

    def test_respects_limit(self):
        needs = [f"need {i}" for i in range(10)]
        result = _top_unmet_needs(needs, limit=3)
        assert len(result) == 3

    def test_empty_input(self):
        assert _top_unmet_needs([]) == []

    def test_filters_empty_strings(self):
        needs = ["", "Real need", ""]
        result = _top_unmet_needs(needs)
        assert result == ["Real need"]


class TestClusterResultDefaults:
    def test_required_fields_only(self):
        r = ClusterResult(cluster_id=0, label="Prior auth delays")
        assert r.post_count == 0
        assert r.sample_posts == []
        assert r.communities == []
        assert r.top_unmet_needs == []
        assert r.dominant_sentiment == ""
        assert r.x == 0.0
        assert r.y == 0.0

    def test_noise_cluster_id(self):
        r = ClusterResult(cluster_id=-1, label="Noise / uncategorized")
        assert r.cluster_id == -1

    def test_post_count_independent_of_post_ids(self):
        # post_count is set explicitly, not derived from post_ids length
        r = ClusterResult(cluster_id=1, label="Test", post_ids=["a", "b", "c"], post_count=3)
        assert r.post_count == 3
