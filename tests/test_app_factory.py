import os
import tempfile
import unittest
from pathlib import Path

from ilya import create_app

try:
    import flask  # noqa: F401

    HAS_FLASK = True
except Exception:
    HAS_FLASK = False


ROOT = Path(__file__).resolve().parents[1]


class AppFactoryTest(unittest.TestCase):
    @unittest.skipUnless(HAS_FLASK, "Flask is not installed in the available validation interpreter")
    def test_create_app_healthz(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.environ["ILYA_CACHE_DIR"] = temp_dir
            os.environ["ILYA_INDEX_DIR"] = os.path.join(temp_dir, "index")
            os.environ["ILYA_SESSION_DIR"] = os.path.join(temp_dir, "sessions")
            os.environ["ILYA_DATA_DIR"] = str(ROOT / "data")
            os.environ["ILYA_EMBEDDINGS_ENABLED"] = "0"
            os.environ["ILYA_SESSION_BACKEND"] = "cookie"

            app = create_app()
            client = app.test_client()
            response = client.get("/healthz")

            self.assertEqual(response.status_code, 200)
            payload = response.get_json()
            self.assertEqual(payload["status"], "ok")
            self.assertGreater(payload["knowledge_chunks"], 0)
            self.assertGreater(payload["program_entries"], 0)


if __name__ == "__main__":
    unittest.main()
