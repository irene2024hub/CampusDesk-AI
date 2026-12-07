"""Fast checks for the packaged CampusDesk AI deployment assets.

Run with: python -m unittest discover -s tests -v
These checks do not download or load the large language models.
"""
import csv
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class PackageIntegrityTests(unittest.TestCase):
    def test_manifest_and_notice_files(self):
        manifest_path = ROOT / "data" / "source_manifest.csv"
        self.assertTrue(manifest_path.is_file())
        with manifest_path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 8)
        required = {"doc_id", "title", "format", "date", "version", "amends", "permission", "file"}
        self.assertTrue(required.issubset(rows[0]))
        self.assertEqual(len({r["doc_id"] for r in rows}), len(rows))
        for row in rows:
            self.assertTrue((ROOT / "data" / "notices" / row["file"]).is_file(), row["file"])

    def test_amendment_register(self):
        path = ROOT / "data" / "amendment_register.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(rows)
        required = {"rule_id", "topic", "old_doc_id", "new_doc_id", "old_rule", "replacement_rule", "effective_date", "keywords"}
        self.assertTrue(required.issubset(rows[0]))

    def test_classifier_and_metadata(self):
        self.assertTrue((ROOT / "artifacts" / "checkpoints" / "baseline.joblib").is_file())
        with (ROOT / "artifacts" / "run_metadata.json").open(encoding="utf-8") as f:
            metadata = json.load(f)
        self.assertEqual(metadata.get("selected_classifier"), "baseline")

    def test_passage_embedding_alignment(self):
        with (ROOT / "artifacts" / "index" / "passages.json").open(encoding="utf-8") as f:
            passages = json.load(f)
        embeddings = np.load(ROOT / "artifacts" / "index" / "passage_embeddings.npy")
        self.assertEqual(embeddings.ndim, 2)
        self.assertEqual(embeddings.shape[0], len(passages))
        self.assertTrue(np.isfinite(embeddings).all())


if __name__ == "__main__":
    unittest.main()
