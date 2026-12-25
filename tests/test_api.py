import unittest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


class TestAPI(unittest.TestCase):
    def test_health_endpoint(self):
        res = client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("ffmpeg", data)

    def test_engines_status_endpoint(self):
        res = client.get("/api/processing/engines")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("selection", data)
        self.assertIn("tracking", data)
        self.assertIn("depth", data)
        self.assertIn("matting", data)
        self.assertIn("temporal", data)
        self.assertIsInstance(data["depth"], list)
        self.assertIsInstance(data["temporal"], list)

    def test_manifest_missing_returns_404(self):
        res = client.get("/api/frames/nonexistent_video_id/manifest")
        self.assertEqual(res.status_code, 404)

    def test_pipeline_status_missing_returns_404(self):
        res = client.get("/api/processing/nonexistent_video_id/status")
        self.assertEqual(res.status_code, 404)


if __name__ == "__main__":
    unittest.main()
