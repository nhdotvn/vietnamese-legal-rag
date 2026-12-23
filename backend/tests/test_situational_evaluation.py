import unittest

from scripts.evaluate_situations import citation_coverage, load_dataset


class SituationalEvaluationTest(unittest.TestCase):
    def test_citation_coverage_matches_article_and_required_clauses(self):
        expected = [
            {
                "document_number": "91/2015/QH13",
                "article": "Điều 21",
                "clauses": ["Khoản 3", "Khoản 4"],
            }
        ]
        actual = [
            {
                "document_number": "91/2015/QH13",
                "article": "Điều 21",
                "clause": "Điều 21, Khoản 3",
            }
        ]

        result = citation_coverage(expected, actual)

        self.assertEqual(result["matched_article_count"], 1)
        self.assertEqual(result["matched_clause_count"], 1)
        self.assertEqual(result["clause_recall"], 0.5)
        self.assertEqual(result["checks"][0]["missing_clauses"], ["Khoản 4"])

    def test_dataset_is_readable_and_has_expected_scope_mix(self):
        from scripts.evaluate_situations import DEFAULT_DATASET

        dataset, digest = load_dataset(DEFAULT_DATASET)

        self.assertEqual(len(digest), 64)
        self.assertGreaterEqual(len(dataset["cases"]), 10)
        self.assertTrue(any(case["scope"] == "out_of_corpus" for case in dataset["cases"]))
        self.assertTrue(any(case["difficulty"] == "hard" for case in dataset["cases"]))


if __name__ == "__main__":
    unittest.main()
