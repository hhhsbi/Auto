"""
test_review.py —— 评审解析与引用校验回归测试

覆盖历史上容易误判的场景：全角冒号、x/10、x分、JSON，以及越界 [来源N]。
"""
from main import _extract_review_score, _invalid_citation_ids


class TestReviewScore:
    def test_halfwidth_colon(self):
        assert _extract_review_score("评分: 8.5分") == 8.5

    def test_fullwidth_colon(self):
        assert _extract_review_score("评分：9分\n修改建议：...") == 9.0

    def test_slash_ten(self):
        assert _extract_review_score("Score: 7/10") == 7.0

    def test_json(self):
        assert _extract_review_score('{"score": 8, "feedback": "ok"}') == 8.0

    def test_clamped(self):
        assert _extract_review_score("评分: 12分") == 10.0
        assert _extract_review_score("评分: -3分") == 0.0

    def test_missing_returns_none(self):
        assert _extract_review_score("写得还可以，但需要补充数据") is None


class TestCitationValidation:
    def test_valid_citations(self):
        assert _invalid_citation_ids("结论[来源1]，数据[来源3]。", 3) == []

    def test_out_of_range(self):
        assert _invalid_citation_ids("结论[来源1]，数据[来源5]。", 3) == [5]

    def test_zero_and_negative(self):
        assert _invalid_citation_ids("[来源0] [来源2]", 2) == [0]

    def test_no_citations(self):
        assert _invalid_citation_ids("没有引用", 3) == []
