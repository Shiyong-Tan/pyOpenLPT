import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from gui.views.tracking_view import TrackingView


class CheckpointConfigCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        self.output = self.project / "results"
        self.view = TrackingView()
        for name in ("camA.txt", "camB.txt", "listA.txt", "listB.txt", "object.txt"):
            (self.project / name).write_text("fixture", encoding="utf-8")

    def config(self, labels):
        rows = [
            ("Frame Range", "0,999"), ("Frame Rate", "1"), ("Number of Threads", "1"),
            ("Number of Cameras", "2"), ("Camera File Path", "camA.txt,255\ncamB.txt,255"),
            ("Image File Path", "listA.txt\nlistB.txt"), ("View Volume", "-1,1,-1,1,-1,1"),
            ("Voxel to MM", "0.1"), ("Output Folder Path", "results/"),
            ("Object Types", "Tracer"), ("STB Config Files", "object.txt"),
            ("Flag to load previous track files", "0,-1"),
        ]
        contents = "\n".join(("# " + label + "\n" if labels else "") + value
                             for label, value in rows)
        (self.project / "config.txt").write_text(contents, encoding="utf-8")
        return contents

    def prepare(self):
        # Use the GUI's normal preparation and preflight paths.
        run, output = self.view._prepare_checkpoint_run(str(self.project))
        valid, message = self.view._check_project_files(str(self.project), run)
        self.assertTrue(valid, message)
        self.assertEqual(Path(output), self.output)
        return Path(run)

    def checkpoint(self):
        frame = 499
        folder = self.output / "Checkpoints" / "object_0" / f"frame_{frame}"
        folder.mkdir(parents=True)
        for name in self.view._checkpoint_required_files(frame, "Tracer"):
            (folder / name).touch()
        return folder

    def test_fresh_config_without_legacy_track_paths(self):
        original = self.config(labels=True)
        self.prepare()
        self.assertEqual((self.project / "config.txt").read_text(), original)
        identity = json.loads((self.output / ".openlpt_current_run_identity.json").read_text())
        self.assertEqual([len(identity[key]) for key in ("camera_files", "image_lists", "object_configs")],
                         [2, 2, 1])

    def test_compact_config_can_resume_with_matching_identity(self):
        original = self.config(labels=False)
        self.prepare()
        folder = self.checkpoint()
        shutil.copyfile(self.output / ".openlpt_current_run_identity.json", folder / "run_identity.json")
        self.view.resume_checkpoint_cb.setChecked(True)
        runtime = self.prepare().read_text().splitlines()
        self.assertEqual(runtime[-2], "1,499")
        self.assertEqual((self.project / runtime[-1]).resolve(), folder)
        self.assertEqual((self.project / "config.txt").read_text(), original)

    def test_missing_and_mismatched_checkpoint_identity(self):
        self.config(labels=False)
        self.prepare()
        folder = self.checkpoint()
        (folder / "run_identity.json").unlink()
        self.view.resume_checkpoint_cb.setChecked(True)
        with self.assertRaisesRegex(ValueError, "(?i)identity"):
            self.prepare()
        shutil.copyfile(self.output / ".openlpt_current_run_identity.json", folder / "run_identity.json")
        (self.project / "listB.txt").write_text("different inputs")
        with self.assertRaisesRegex(ValueError, "(?i)do not match"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
