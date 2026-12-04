import csv
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from gui.views.tracking_view import TrackingView, TrackLoaderWorker


class SelectedOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.view = TrackingView()
        self.view.proj_path_edit.setText(str(self.project))
        for folder in ["user-cal", "camFile", "lists", "alternate-cal"]:
            (self.project / folder).mkdir()
        for name in ["user-cal/cam8.txt", "user-cal/third-camera.txt", "lists/alpha.txt",
                     "lists/beta.txt", "camFile/cam3.txt", "camFile/cam8.txt",
                     "alternate-cal/preset_cam8.txt", "alternate-cal/preset_cam3.txt", "bubbleConfig.txt"]:
            (self.project / name).write_text("fixture")
        self.config = self.project / "config.txt"
        self.config.write_text("""# Frame Range
0,9
# Frame Rate
1
# Number of Threads
1
# Number of Cameras
2
# Camera File Path, Max Intensity
user-cal/cam8.txt,4095
user-cal/third-camera.txt,1023
# Image File Path
lists/beta.txt
lists/alpha.txt
# View Volume
-1,1,-1,1,-1,1
# Voxel to MM
0.002
# Output Folder Path
configured/
# Object Types
Bubble
# STB Config Files
bubbleConfig.txt
# Flag to load previous track files
0,-1
""")
        self.selected = self.project / "chosen"
        self.stale = self.project / "Results"
        self.empty = self.project / "empty"

    def write_track(self, folder, world_x):
        tracks = folder / "ConvergeTrack"
        tracks.mkdir(parents=True)
        with (tracks / "LongTrackActive_2.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ID", "Frame", "X", "Y", "Z", "R3D", "cam0_x", "cam0_y",
                             "cam0_r", "cam1_x", "cam1_y", "cam1_r"])
            writer.writerow([1, 2, world_x, 2, 3, 4, 80, 81, 5, 30, 31, 6])

    def read_worker(self, directory):
        got = []
        worker = TrackLoaderWorker(str(self.project), str(directory))
        worker.finished.connect(lambda *args: got.append(args))
        worker.run()
        return got[0]

    def test_runtime_preserves_configured_row_order_paths_and_intensity(self):
        self.view.lpt_output_path_edit.setText("chosen")
        for first in ("user-cal/cam8.txt", "alternate-cal/preset_cam8.txt"):
            self.config.write_text(self.config.read_text().replace("user-cal/cam8.txt", first))
            before = self.config.read_bytes()
            result = self.view._prepare_lpt_run_config(str(self.project))
            runtime = Path(result[0]).read_text()
            self.assertEqual(runtime, self.config.read_text().replace("configured/", "chosen"))
            self.assertTrue(self.view._check_project_files(str(self.project), result[0])[0])
            self.assertEqual(self.config.read_bytes(), before)

    def test_output_field_explains_what_uses_the_selection(self):
        tooltip = self.view.lpt_output_path_edit.toolTip()
        self.assertIn("track statistics", tooltip)
        self.assertIn("VSC uses the output folder in the project configuration", tooltip)

    def test_standard_run_uses_master_or_a_private_output_override(self):
        from unittest.mock import Mock
        self.view.process = Mock()
        self.write_track(self.stale, 99)
        before = self.config.read_bytes()
        for chosen in ("", str(self.selected)):
            self.view.lpt_output_path_edit.setText(chosen)
            self.view._run_tracking()
            args = self.view.process.start.call_args.args[-1]
            run_file = Path(args[-1])
            self.assertEqual(run_file.parent, self.project)
            self.assertEqual(run_file == self.config, not chosen)
            expected = self.config.read_text().replace("configured/", "chosen") if chosen else self.config.read_text()
            self.assertEqual(run_file.read_text(), expected)
            self.view.cached_result_key = self.view._selected_result_context()
            self.view._on_process_finished(0, None)
            self.assertIsNone(self.view.cached_result_key)
            self.assertEqual(run_file.exists(), not chosen)
            self.assertEqual(self.config.read_bytes(), before)

    def test_bubble_columns_and_explicit_empty_directory(self):
        self.write_track(self.selected, 11)
        self.write_track(self.stale, 99)
        self.empty.mkdir()
        sizes, xyz, obj, obs = self.read_worker(self.selected)
        self.assertEqual(obj, "Bubble")
        track = next(iter(xyz))
        self.assertEqual(tuple(xyz[track][0]), (2, 11, 2, 3, 4))
        self.assertEqual(obs[track][0][1], {0: (80., 81., 5.), 1: (30., 31., 6.)})
        self.assertFalse(self.read_worker(self.empty)[0])

    def test_statistics_refreshes_when_output_changes(self):
        self.write_track(self.selected, 11)
        self.empty.mkdir()
        self.view.lpt_output_path_edit.setText(str(self.selected))
        self.view._load_track_statistics()
        def wait():
            deadline = time.monotonic() + 5
            while self.view.is_loading and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            for _ in range(10):
                self.app.processEvents()
            self.assertFalse(self.view.is_loading)
        wait()
        self.assertTrue(self.view.cached_lengths)
        self.view.lpt_output_path_edit.setText(str(self.empty))
        self.view._load_track_statistics()
        wait()
        self.assertFalse(self.view.cached_lengths)


    def test_completed_background_load_cannot_replace_a_newer_selection(self):
        self.view.lpt_output_path_edit.setText(str(self.selected))
        self.view._loading_result_key = self.view._selected_result_context()
        self.view.lpt_output_path_edit.setText(str(self.empty))
        with patch("gui.views.tracking_view.QTimer.singleShot") as reload:
            self.view._on_statistics_loaded({1: 2}, {}, "Bubble", {})
        self.assertIsNone(self.view.cached_result_key)
        reload.assert_called_once()

    def test_project_default_and_positional_native_configuration(self):
        self.view._set_default_output_for_project(str(self.project))
        self.assertEqual(Path(self.view.lpt_output_path_edit.text()), self.project / "configured")
        self.config.write_text("\n".join(line for line in self.config.read_text().splitlines()
                                           if not line.startswith("#")) + "\n")
        before = self.config.read_bytes()
        self.view.lpt_output_path_edit.setText("chosen")
        path, _ = self.view._prepare_lpt_run_config(str(self.project))
        self.assertTrue(self.view._check_project_files(str(self.project), path)[0])
        self.assertEqual(Path(path).read_text(), self.config.read_text().replace("configured/", "chosen"))
        self.assertEqual(self.config.read_bytes(), before)
