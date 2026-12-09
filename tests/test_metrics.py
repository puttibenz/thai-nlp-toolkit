import unittest

from evaluation.metrics import (
    _token_f1,
    compute_ner_metrics,
    compute_qa_metrics,
    compute_sentiment_metrics,
)


class TestMetrics(unittest.TestCase):
    def test_ner_metrics(self):
        pred_ner = [
            ["B-PER", "I-PER", "O", "B-LOC"],
            ["O", "B-ORG", "I-ORG", "O"],
        ]
        ref_ner = [
            ["B-PER", "I-PER", "O", "B-LOC"],
            ["O", "B-ORG", "O", "O"],  # I-ORG boundary mismatch
        ]

        m = compute_ner_metrics(pred_ner, ref_ner)
        self.assertGreater(m["ner_f1"], 0)
        self.assertLessEqual(m["ner_precision"], 1.0)
        self.assertLessEqual(m["ner_recall"], 1.0)

        perfect = compute_ner_metrics(ref_ner, ref_ner)
        self.assertEqual(perfect["ner_f1"], 1.0, f"perfect NER F1 should be 1.0: {perfect}")

    def test_sentiment_metrics(self):
        pred_sent = [2, 0, 1, 2, 0]
        ref_sent = [2, 0, 1, 0, 1]  # 3/5 correct

        m = compute_sentiment_metrics(pred_sent, ref_sent)
        self.assertEqual(m["sentiment_accuracy"], 0.6)
        self.assertGreater(m["sentiment_macro_f1"], 0)
        self.assertLessEqual(m["sentiment_macro_f1"], 1.0)

        perfect = compute_sentiment_metrics(ref_sent, ref_sent)
        self.assertEqual(perfect["sentiment_accuracy"], 1.0)
        self.assertEqual(perfect["sentiment_macro_f1"], 1.0)

    def test_qa_metrics(self):
        pred_qa = [
            {"prediction_text": "พ.ศ. 2325"},
            {"prediction_text": "รัชกาลที่ 1"},
            {"prediction_text": "ผิดทั้งหมด"},
        ]
        ref_qa = [
            {"answers": {"text": ["พ.ศ. 2325", "2325"]}},
            {"answers": {"text": ["รัชกาลที่ 1"]}},
            {"answers": {"text": ["สมชาย"]}},
        ]

        m = compute_qa_metrics(pred_qa, ref_qa)
        self.assertGreater(m["qa_exact_match"], 0)
        self.assertGreaterEqual(m["qa_f1"], m["qa_exact_match"])

        f1 = _token_f1("พ.ศ. 2325", "พศ 2325")
        self.assertGreater(f1, 0, "token F1 should award partial credit")

    def test_qa_thai_char_f1_fallback(self):
        # Continuous Thai strings without spaces should fall back to character-level F1
        f1 = _token_f1("กรุงเทพมหานคร", "กรุงเทพ")
        self.assertGreater(f1, 0.5)
        self.assertLess(f1, 1.0)


if __name__ == "__main__":
    unittest.main()