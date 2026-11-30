"""The supplementary read-only status entry never resumes computation."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snn_mechanism_study.experiments.e1_m1.common import STUDY, write_json
from .inspect import describe


class StatusTests(unittest.TestCase):
    def check(self, recorded, alive):
        parent = STUDY / "results/_test_e2_sham"
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            root = Path(temporary)
            write_json(root / "progress.json", {
                "status": recorded, "sessions": [{"process": {"pid": 1, "creation_token": "fixture"}}],
                "completed_snapshots": 2, "planned_snapshots": 2, "completed_branches": 1,
                "planned_branches": 4, "current": "fixture"})
            before = (root / "progress.json").read_bytes()
            with patch("snn_mechanism_study.experiments.e2_m1.run.process_matches", return_value=alive):
                value = describe(root)
            self.assertEqual((root / "progress.json").read_bytes(), before)
            return value

    def test_dead_worker_is_interrupted_not_running(self):
        value = self.check("running", False)
        self.assertEqual(value["recorded_status"], "running")
        self.assertEqual(value["status"], "interrupted")
        self.assertFalse(value["worker_alive"])

    def test_live_worker_remains_running(self):
        value = self.check("running", True)
        self.assertEqual(value["status"], "running")
        self.assertTrue(value["worker_alive"])

    def test_completed_worker_is_not_reported_alive(self):
        value = self.check("acceptance_completed", True)
        self.assertEqual(value["status"], "acceptance_completed")
        self.assertFalse(value["worker_alive"])


if __name__ == "__main__":
    unittest.main()
