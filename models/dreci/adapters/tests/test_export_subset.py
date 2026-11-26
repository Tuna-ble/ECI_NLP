import json
import tempfile
import unittest
from pathlib import Path
from models.dreci.adapters.export_subset import load_subset_doc_ids

class ExportSubsetSplitTests(unittest.TestCase):
    def write_split(self, temp_dir, payload):
        path = Path(temp_dir) / "splits.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_load_subset_preserves_document_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_split(tmp, {"llm_subset": {"fold": 1, "docs": ["b", "a", "c"]}})
            fold, docs = load_subset_doc_ids(path)
            self.assertEqual(fold, 1)
            self.assertEqual(docs, ["b", "a", "c"])

    def test_duplicate_documents_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_split(tmp, {"llm_subset": {"fold": 1, "docs": ["a", "a"]}})
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_subset_doc_ids(path)

    def test_empty_docs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_split(tmp, {"llm_subset": {"fold": 1, "docs": []}})
            with self.assertRaisesRegex(ValueError, "non-empty docs"):
                load_subset_doc_ids(path)

if __name__ == "__main__":
    unittest.main()
