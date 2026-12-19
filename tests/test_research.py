import unittest

from research import Answer, CASES, FORMAT, RULES, queries, score


class ResearchTest(unittest.TestCase):
    def test_quality(self):
        answer = '{"shortAnswer":"да","description":"совпадают"}'
        self.assertEqual(score(answer, "да"), dict(valid=True, correct=True))
        self.assertEqual(score(answer, "нет"), dict(valid=True, correct=False))
        for bad in ("", "текст " + answer, answer.replace("да", "возможно"),
                    answer[:-1] + ', "extra": 1}', '{"shortAnswer":"да"}'):
            self.assertEqual(score(bad, "да"), dict(valid=False, correct=False))
        self.assertFalse(Answer.model_json_schema()["additionalProperties"])

    def test_series(self):
        first, follow, fresh, *series = queries()
        self.assertIn("РИФ-739", first[1])
        self.assertEqual(follow[1], fresh[1])
        self.assertNotIn("РИФ-739", fresh[1])
        self.assertGreaterEqual(len(CASES), 5)
        self.assertEqual(len(series), len(CASES) * 2)
        for i, (case, expected) in enumerate(CASES):
            self.assertEqual(series[i], ("Промпт", RULES + FORMAT + "\n" + case, expected))
            self.assertEqual(series[i + len(CASES)], ("JSON Schema", RULES + "\n" + case, expected))

    def test_missing_metrics(self):
        from tables import numbers
        rows = [{"input_tokens": 0, "run_seconds": 2}, {"run_seconds": 3, "ttft": None}]
        self.assertEqual(list(numbers(rows)), ["0", "н/д", "н/д", "н/д", "2.5"])
