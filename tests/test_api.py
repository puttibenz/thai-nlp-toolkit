import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import inference.api as api_module


class TestInferenceAPI(unittest.TestCase):
    def setUp(self):
        api_module.pipeline = None

    def tearDown(self):
        api_module.pipeline = None

    def _make_mock_pipeline(self):
        mock_pipeline = MagicMock()

        def fake_predict(text, tasks, question=None, context=None):
            result = {}
            if "ner" in tasks:
                result["ner"] = [
                    {"token": "สมชาย", "label": "B-PERSON"},
                    {"token": "ไป", "label": "O"},
                    {"token": "เชียงใหม่", "label": "B-LOCATION"},
                ]
            if "sentiment" in tasks:
                result["sentiment"] = {
                    "label": "positive",
                    "confidence": 0.88,
                    "scores": {"negative": 0.04, "neutral": 0.08, "positive": 0.88},
                }
            if "qa" in tasks:
                result["qa"] = {
                    "answer": "76 จังหวัด",
                    "start": 8,
                    "end": 10,
                    "confidence": 0.72,
                }
            return result

        mock_pipeline.predict.side_effect = fake_predict
        return mock_pipeline

    def test_health_when_model_not_loaded(self):
        with patch.object(api_module, "ThaiNLPPipeline", side_effect=FileNotFoundError("no model")):
            with TestClient(api_module.app) as client:
                resp = client.get("/health")
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["status"], "model_not_loaded")
                self.assertIn("model_dir", body)

    def test_health_when_model_loaded(self):
        mock_pipe = self._make_mock_pipeline()
        with patch.object(api_module, "ThaiNLPPipeline", return_value=mock_pipe):
            with TestClient(api_module.app) as client:
                resp = client.get("/health")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["status"], "ok")

    def test_list_tasks(self):
        with patch.object(api_module, "ThaiNLPPipeline", side_effect=FileNotFoundError("no model")):
            with TestClient(api_module.app) as client:
                resp = client.get("/tasks")
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(set(data["supported_tasks"]), {"ner", "sentiment", "qa"})
                self.assertIn("question", data["usage"]["qa"]["required"])
                self.assertIn("context", data["usage"]["qa"]["required"])

    def test_predict_returns_503_when_model_not_loaded(self):
        with patch.object(api_module, "ThaiNLPPipeline", side_effect=FileNotFoundError("no model")):
            with TestClient(api_module.app) as client:
                resp = client.post(
                    "/predict",
                    json={"text": "สวัสดีครับ", "tasks": ["sentiment"]},
                )
                self.assertEqual(resp.status_code, 503)

    def test_predict_ner_and_sentiment_success(self):
        mock_pipe = self._make_mock_pipeline()
        with patch.object(api_module, "ThaiNLPPipeline", return_value=mock_pipe):
            with TestClient(api_module.app) as client:
                resp = client.post(
                    "/predict",
                    json={"text": "สมชายไปเชียงใหม่", "tasks": ["ner", "sentiment"]},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(len(body["ner"]), 3)
                self.assertEqual(body["ner"][0]["label"], "B-PERSON")
                self.assertEqual(body["sentiment"]["label"], "positive")
                self.assertIsNone(body["qa"])

    def test_predict_qa_only_without_text_success(self):
        mock_pipe = self._make_mock_pipeline()
        with patch.object(api_module, "ThaiNLPPipeline", return_value=mock_pipe):
            with TestClient(api_module.app) as client:
                resp = client.post(
                    "/predict",
                    json={
                        "tasks": ["qa"],
                        "question": "ประเทศไทยมีกี่จังหวัด?",
                        "context": "ประเทศไทยแบ่งเขตการปกครองออกเป็น 76 จังหวัด",
                    },
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["qa"]["answer"], "76 จังหวัด")
                self.assertIsNone(body["ner"])
                self.assertIsNone(body["sentiment"])

    def test_predict_all_tasks_success(self):
        mock_pipe = self._make_mock_pipeline()
        with patch.object(api_module, "ThaiNLPPipeline", return_value=mock_pipe):
            with TestClient(api_module.app) as client:
                resp = client.post(
                    "/predict",
                    json={
                        "text": "สมชายไปเชียงใหม่",
                        "tasks": ["ner", "sentiment", "qa"],
                        "question": "ประเทศไทยมีกี่จังหวัด?",
                        "context": "ประเทศไทยแบ่งเขตการปกครองออกเป็น 76 จังหวัด",
                    },
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertIsNotNone(body["ner"])
                self.assertIsNotNone(body["sentiment"])
                self.assertIsNotNone(body["qa"])

    def test_predict_validation_errors(self):
        mock_pipe = self._make_mock_pipeline()
        with patch.object(api_module, "ThaiNLPPipeline", return_value=mock_pipe):
            with TestClient(api_module.app) as client:
                invalid_payloads = [
                    # empty / whitespace text for NER/Sentiment
                    {"text": "   ", "tasks": ["ner"]},
                    {"text": "", "tasks": ["sentiment"]},
                    # text exceeding 5000 chars
                    {"text": "ก" * 5001, "tasks": ["sentiment"]},
                    # empty tasks
                    {"text": "สวัสดี", "tasks": []},
                    # unsupported task
                    {"text": "สวัสดี", "tasks": ["summarization"]},
                    # qa missing question or context
                    {"tasks": ["qa"], "context": "ประเทศไทยมี 76 จังหวัด"},
                    {"tasks": ["qa"], "question": "มีกี่จังหวัด?"},
                    {"tasks": ["qa"], "question": "  ", "context": "ประเทศไทยมี 76 จังหวัด"},
                ]
                for payload in invalid_payloads:
                    with self.subTest(payload=payload):
                        resp = client.post("/predict", json=payload)
                        self.assertEqual(resp.status_code, 422)

    def test_predict_internal_error_returns_500(self):
        mock_pipe = MagicMock()
        mock_pipe.predict.side_effect = RuntimeError("unexpected tensor mismatch")
        with patch.object(api_module, "ThaiNLPPipeline", return_value=mock_pipe):
            with TestClient(api_module.app) as client:
                resp = client.post(
                    "/predict",
                    json={"text": "สวัสดี", "tasks": ["sentiment"]},
                )
                self.assertEqual(resp.status_code, 500)


if __name__ == "__main__":
    unittest.main()
