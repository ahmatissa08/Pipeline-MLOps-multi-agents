import tempfile
import unittest
from pathlib import Path

from scripts.ci_csv_input import MAX_BYTES, load_input, read_config


class PublicCSVTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.csv = self.root / "demo.csv"
        self.csv.write_text("classe,mesure\n0,2.5\n1,3.2\n", encoding="utf-8")
        self.cfg = self.root / "dataset.yml"
        self.config()

    def config(self, csv='demo.csv', target='classe', task='binary'):
        self.cfg.write_text(f"csv: {csv}\ntarget: {target}\ntask: {task}\n", encoding="utf-8")

    def test_reads_target_in_first_column(self):
        raw, cfg = load_input(self.root)
        self.assertEqual(cfg, {"csv": "demo.csv", "target": "classe", "task": "binary"})
        self.assertEqual(raw, self.csv.read_bytes())

    def test_missing_target(self):
        self.config(target="absente")
        with self.assertRaisesRegex(ValueError, "cible absente"):
            load_input(self.root)

    def test_rejects_path_traversal(self):
        self.config(csv="../demo.csv")
        with self.assertRaisesRegex(ValueError, "sans dossier"):
            read_config(self.root)

    def test_rejects_oversized_csv(self):
        with self.csv.open("wb") as stream:
            stream.truncate(MAX_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "10 Mio"):
            read_config(self.root)

    def test_rejects_invalid_task(self):
        self.config(task="ensemble")
        with self.assertRaisesRegex(ValueError, "task"):
            read_config(self.root)

    def test_rejects_csv_symlink(self):
        self.csv.unlink()
        self.csv.symlink_to(self.cfg)
        with self.assertRaisesRegex(ValueError, "10 Mio"):
            read_config(self.root)
