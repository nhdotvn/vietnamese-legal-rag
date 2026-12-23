import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.scenario_answering import _planner_prompt, answer_situation


def completion(*issues):
    content = json.dumps({"issues": [dict(question=f"Vấn đề {i}", search_query="tra cứu", clarification_codes=codes)
                                     for i, codes in enumerate(issues, 1)]}, ensure_ascii=False)
    return SimpleNamespace(model="test", usage=None, choices=[
        SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))])


class Retrieved(Exception):
    pass


class MissingFactTest(unittest.TestCase):
    def ask(self, question, *issues):
        with (
            patch("app.scenario_answering._provider_settings", return_value=("test", "key", "url")),
            patch("app.scenario_answering._request_issue_plan", return_value=completion(*issues)),
            patch("app.scenario_answering.retrieve_issue_evidence", side_effect=Retrieved) as retrieve,
        ):
            return answer_situation(question), retrieve.call_count

    def test_user_asking_what_is_missing_is_asked_back_without_retrieval(self):
        for question in (
            "Cháu tôi muốn đổi họ, tôi chưa cho biết tuổi. Cần hỏi gì để xét việc cháu đồng ý?",
            "Vợ chồng ở khác nơi, chưa biết hai bên có thống nhất hay chưa. Muốn xét điều kiện này cần hỏi gì?",
            "Bố mẹ ở hai nơi. Tôi chưa nói con nhỏ sống với ai. Cần làm rõ gì để xác định nơi cư trú?",
            "Tôi muốn mua hàng nhưng chưa nói dùng làm gì. Cần biết gì để xét ngoại lệ?",
            "Con tôi muốn mua xe. Tôi phải cho biết thêm thông tin gì để xác định cháu có cần người đại diện?",
        ):
            result, retrieved = self.ask(question, [])
            self.assertEqual((result.status, retrieved), ("needs_clarification", 0), question)
            self.assertEqual(result.issues[0].result.citations, (), question)

    def test_the_question_names_the_facts_the_planner_picked(self):
        result, _ = self.ask("Tôi chưa nói tuổi và mục đích mua. Cần hỏi gì?",
                             ["missing_fact", "age"], ["purpose", "age"])
        self.assertEqual(len(result.issues), 1)
        self.assertIn("Độ tuổi", result.answer)
        self.assertIn("mục đích", result.answer)
        self.assertEqual(result.answer.count("Độ tuổi"), 1)

    def test_each_new_fact_code_has_a_specific_question(self):
        for code, word in (("agreement", "thống nhất"), ("residence", "sinh sống"),
                           ("purpose", "mục đích"), ("asset_type", "loại tài sản")):
            result, _ = self.ask("Cần hỏi lại.", [code])
            self.assertIn(word, result.answer, code)

    def test_planner_instructions_only_change_for_turns_that_ask_what_is_missing(self):
        ordinary = _planner_prompt("Ảnh chụp tại sự kiện công cộng có được dùng quảng cáo không?")
        asking = _planner_prompt("Tôi chưa cho biết tuổi. Cần hỏi gì để xét việc cháu đồng ý?")
        for code in ("agreement", "residence", "purpose", "asset_type"):
            self.assertNotIn(code, ordinary)
            self.assertIn(code, asking)
        self.assertNotIn("cần hỏi", ordinary)

    def test_ordinary_legal_questions_still_retrieve(self):
        for question in (
            "Tôi chưa biết thủ tục, cần biết gì để sang tên sổ đỏ?",
            "Khi ký hợp đồng thuê nhà tôi cần biết gì?",
            "Người sử dụng đất phải cung cấp thông tin gì khi đăng ký?",
            "Mua bán qua email cần xét những gì; dữ kiện nào còn thiếu?",
            "Người 16 tuổi mua laptop, cần xác minh điều gì?",
        ):
            result, retrieved = self.ask(question, [])
            self.assertEqual(retrieved, 1, question)
