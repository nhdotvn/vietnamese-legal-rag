import unittest
from datetime import date

from app.validity import application_date


class BeforeClauseTest(unittest.TestCase):
    def test_before_an_everyday_action_needs_no_date(self):
        for value in ("Trước khi ký hợp đồng thuê nhà, tôi cần kiểm tra giấy tờ gì?",
                      "Công ty tôi sắp đóng cửa, trước khi giải thể phải trả hết nợ không?",
                      "Hai người cần đáp ứng điều kiện gì trước khi kết hôn?",
                      "Trước khi chuyển nhượng đất có phải hòa giải tranh chấp không?",
                      "Trước khi hợp đồng có hiệu lực, bên mua được rút lại đề nghị không?",
                      "Trước khi thay thế người giám hộ cần làm thủ tục gì?",
                      "Trước khi sửa đổi hợp đồng có cần hỏi người bảo lãnh không?"):
            self.assertIsInstance(application_date(value), date, value)

    def test_before_a_change_in_law_still_requires_a_date(self):
        for value in ("Trước khi Luật Đất đai mới có hiệu lực thì thu hồi đất thế nào?",
                      "Trước khi có luật mới, con riêng được thừa kế không?",
                      "Trước khi Bộ luật Dân sự được sửa đổi thì thời hiệu là bao lâu?",
                      "Trước khi quy định này được ban hành thì xử lý ra sao?",
                      "Cho tôi xem Điều 45 trước khi sửa đổi.",
                      "Nội dung Điều 3 trước khi bị thay thế là gì?"):
            self.assertIsNone(application_date(value), value)
