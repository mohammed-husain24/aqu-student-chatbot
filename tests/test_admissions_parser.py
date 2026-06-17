import os
import tempfile
import unittest
from pathlib import Path

from ilya.admissions import AdmissionsCatalog
from ilya.config import AppConfig


ROOT = Path(__file__).resolve().parents[1]


class AdmissionsParserTest(unittest.TestCase):
    def build_config(self) -> AppConfig:
        temp_dir = tempfile.mkdtemp()
        os.environ["ILYA_CACHE_DIR"] = temp_dir
        os.environ["ILYA_INDEX_DIR"] = os.path.join(temp_dir, "index")
        os.environ["ILYA_SESSION_DIR"] = os.path.join(temp_dir, "sessions")
        os.environ["ILYA_DATA_DIR"] = str(ROOT / "data")
        os.environ["ILYA_EMBEDDINGS_ENABLED"] = "0"
        return AppConfig.from_env(ROOT)

    def test_medicine_threshold_and_stream_are_parsed(self) -> None:
        catalog = AdmissionsCatalog(self.build_config())
        medicine_tracks = [
            program
            for program in catalog.programs
            if program.language == "en" and "medicine" in program.faculty.lower()
        ]
        self.assertTrue(medicine_tracks)
        regular = next(
            program
            for program in medicine_tracks
            if "regular track" in program.specialization.lower() and "tawjihi" in program.specialization.lower()
        )
        parallel = next(
            program
            for program in medicine_tracks
            if "parallel" in program.specialization.lower() and "tawjihi" in program.specialization.lower()
        )

        self.assertAlmostEqual(regular.minimum_average, 96.5)
        self.assertAlmostEqual(parallel.minimum_average, 94.0)
        self.assertIn("scientific", regular.accepted_streams)

    def test_arabic_bachelor_catalog_is_not_sparse_and_matches_engineering(self) -> None:
        catalog = AdmissionsCatalog(self.build_config())
        arabic_bachelors = catalog.programs_for_language("ar", "bachelor")
        self.assertGreater(len(arabic_bachelors), 20)

        engineering = catalog.match_programs("الهندسة", "ar", "bachelor", limit=3)
        self.assertTrue(engineering)
        self.assertTrue(any("الهندسة" in program.faculty for program in engineering))


if __name__ == "__main__":
    unittest.main()
