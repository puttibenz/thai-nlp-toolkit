import unittest
from unittest.mock import MagicMock

import torch

from inference.pipeline import ThaiNLPPipeline


class TestPipelineNER(unittest.TestCase):
    def test_predict_ner_segments_unspaced_thai_words(self):
        pipe = object.__new__(ThaiNLPPipeline)
        pipe.device = torch.device("cpu")

        tok = MagicMock()
        tok.cls_id = 4
        tok.sep_id = 5
        tok.sp.encode.side_effect = lambda w, out_type=int: [10, 11] if len(w) > 3 else [10]
        pipe.tokenizer = tok

        model = MagicMock()
        model.encoder.config.max_seq_len = 512

        def fake_encoder(ids, mask):
            b, t = ids.shape
            return torch.zeros(b, t, 8), None

        def fake_ner_head(hidden):
            b, t, _ = hidden.shape
            logits = torch.zeros(b, t, 7)
            logits[:, :, 0] = 5.0  # default O
            # กรุงเทพมหานคร has len > 3 -> 2 subwords ([10, 11]), so its first subword is at -3 (before second subword -2 and [SEP] -1)
            logits[:, -3, 5] = 10.0
            return logits

        model.encoder.side_effect = fake_encoder
        model.ner_head.side_effect = fake_ner_head
        pipe.model = model

        entities = pipe._predict_ner("นายกรัฐมนตรีเดินทางไปประชุมที่กรุงเทพมหานคร")
        tokens = [e["token"] for e in entities]
        self.assertGreater(len(tokens), 1, "Unspaced Thai text must be segmented into word tokens")
        self.assertIn("กรุงเทพมหานคร", tokens)
        self.assertEqual(entities[-1]["token"], "กรุงเทพมหานคร")
        self.assertEqual(entities[-1]["label"], "B-LOCATION")


if __name__ == "__main__":
    unittest.main()
