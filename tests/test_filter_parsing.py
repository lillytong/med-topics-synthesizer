import pytest
from pipeline.filter import _strip_fence, _parse_decisions, _parse_relevance


class TestStripFence:
    def test_plain_json_unchanged(self):
        text = '[{"id": 1, "decision": "relevant"}]'
        assert _strip_fence(text) == text

    def test_strips_json_code_fence(self):
        text = '```json\n[{"id": 1, "decision": "relevant"}]\n```'
        result = _strip_fence(text)
        assert result.startswith("[")
        assert result.endswith("]")

    def test_strips_plain_code_fence(self):
        text = '```\n[{"id": 1}]\n```'
        result = _strip_fence(text)
        assert result.startswith("[")

    def test_strips_surrounding_whitespace(self):
        text = '  \n[{"id": 1}]\n  '
        assert _strip_fence(text) == '[{"id": 1}]'


class TestParseDecisions:
    def test_valid_decisions(self):
        text = '[{"id": 1, "decision": "relevant"}, {"id": 2, "decision": "irrelevant"}]'
        result = _parse_decisions(text, 2)
        assert result[0]["decision"] == "relevant"
        assert result[1]["decision"] == "irrelevant"

    def test_valid_uncertain(self):
        text = '[{"id": 1, "decision": "uncertain"}]'
        result = _parse_decisions(text, 1)
        assert result[0]["decision"] == "uncertain"

    def test_fallback_on_invalid_json(self):
        result = _parse_decisions("not valid json at all", 3)
        assert len(result) == 3
        assert all(d["decision"] == "uncertain" for d in result)
        assert [d["id"] for d in result] == [1, 2, 3]

    def test_fallback_on_empty_string(self):
        result = _parse_decisions("", 2)
        assert len(result) == 2
        assert all(d["decision"] == "uncertain" for d in result)

    def test_parses_through_code_fence(self):
        text = '```json\n[{"id": 1, "decision": "relevant"}]\n```'
        result = _parse_decisions(text, 1)
        assert result[0]["decision"] == "relevant"


class TestParseRelevance:
    def test_valid_true(self):
        text = '[{"id": 1, "relevant": true, "reason": "clinical question"}]'
        result = _parse_relevance(text, 1)
        assert result[0]["relevant"] is True

    def test_valid_false(self):
        text = '[{"id": 1, "relevant": false, "reason": "student content"}]'
        result = _parse_relevance(text, 1)
        assert result[0]["relevant"] is False

    def test_fallback_keeps_all_on_invalid(self):
        result = _parse_relevance("bad json", 4)
        assert len(result) == 4
        assert all(d["relevant"] is True for d in result)

    def test_fallback_ids_are_sequential(self):
        result = _parse_relevance("bad json", 3)
        assert [d["id"] for d in result] == [1, 2, 3]
