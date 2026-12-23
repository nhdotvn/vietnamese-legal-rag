import unittest
from datetime import date

from app.validity import application_date


class HistoryWordingTest(unittest.TestCase):
    def test_transaction_history_is_not_a_legal_date_request(self):
        for value in ("công ty đăng số điện thoại, lịch sử mua hàng và ảnh chụp tin nhắn",
                      "ngân hàng lộ lịch sử giao dịch của tôi",
                      "trình duyệt lưu lịch sử truy cập thì có phải dữ liệu cá nhân không",
                      "nguồn gốc lịch sử sử dụng đất của gia đình tôi"):
            self.assertIsInstance(application_date(value), date, value)

    def test_legal_history_still_requires_a_date(self):
        for value in ("cho tôi xem lịch sử hiệu lực của Điều 1",
                      "lịch sử sửa đổi Điều 1 thế nào",
                      "quy định trong lịch sử về đất đai",
                      "phiên bản lịch sử của Điều 45",
                      "theo luật cũ trong lịch sử thì sao"):
            self.assertIsNone(application_date(value), value)
