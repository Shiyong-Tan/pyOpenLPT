import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from modules.camera_calibration.wand_calibration.wand_calibrator import (
    WAND_CSV_HEADER, WandCalibrator, detection_resume_path,
    wand_checkpoint_path,
)


class WandCsvTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.csv = self.directory / "wand.csv"
        self.wand = WandCalibrator()

    def write_rows(self, rows, header=WAND_CSV_HEADER):
        with self.csv.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            writer.writerows(rows)

    def test_explicit_labels_win_over_radius_row_order_and_raw_index(self):
        rows = []
        for frame in (0, 1):
            for cam in (3, 8):
                for role, x, radius, raw_idx in (("Large", 5, 10, 0), ("Small", 1, 14, 1)):
                    rows.append([frame, cam, "Raw", raw_idx, x, 9, radius, .72])
                    rows.append([frame, cam, "Filtered_" + role, raw_idx, x, 9, radius, .72])
        self.write_rows(rows)
        self.assertTrue(self.wand.load_wand_data_from_csv(self.csv)[0])
        self.assertEqual([p[0] for p in self.wand.wand_points[0][8]], [1, 5])
        saved = self.directory / "selected.csv"
        self.assertTrue(self.wand.export_wand_data(saved, selected_frames={1})[0])
        reloaded = WandCalibrator()
        self.assertTrue(reloaded.load_wand_data_from_csv(saved)[0])
        self.assertEqual(reloaded.wand_points, {1: self.wand.wand_points[1]})
        self.assertEqual(reloaded.wand_data_raw, self.wand.wand_data_raw)

    def test_duplicate_role_never_stands_in_for_missing_end(self):
        rows = [[1, c, "Filtered_Small", 0, 10, 11, 4, .9] for c in (0, 1)]
        self.write_rows(rows * 2)
        self.wand.load_wand_data_from_csv(self.csv)
        self.assertFalse(self.wand.recover_raw_wand_pairs()[0])
        self.assertFalse(self.wand.wand_points)
        self.write_rows(rows + [[1, 0, "Filtered_Small", 0, 99, 11, 4, .8]])
        ok, message = self.wand.load_wand_data_from_csv(self.csv)
        self.assertFalse(ok)
        self.assertIn("Conflicting", message)

    def test_legacy_columns_without_metric_preserve_label(self):
        rows = [[1, c, idx, 5 + idx, 10, 9, role] for c in (0, 1)
                for idx, role in enumerate(("Filtered_Small", "Filtered_Large"))]
        self.write_rows(rows, ["frame", "cam_id", "pt_idx", "x", "y", "radius", "status"])
        self.assertTrue(self.wand.load_wand_data_from_csv(self.csv)[0])
        self.assertEqual(self.wand.wand_points[1][1][0][3], 0)

    def test_raw_requires_opt_in_and_independent_unambiguous_sizes(self):
        rows = [[f, c, "Raw", i, 10 + i, 11, 4, .9] for f in range(20)
                for c in (0, 1) for i in (0, 1)]
        self.write_rows(rows)
        ok, message = self.wand.load_wand_data_from_csv(self.csv)
        self.assertTrue(ok)  # Raw rows remain available to resume detection.
        self.assertFalse(self.wand.wand_points)
        self.assertIn("raw", message.lower())
        self.assertFalse(self.wand.recover_raw_wand_pairs()[0])

    def test_incomplete_and_failed_writes_keep_published_csv(self):
        self.csv.write_bytes(b"previous completed output")
        self.wand.wand_data_raw = {0: {3: [[9, 9, 2, 1]]}}
        self.wand._save_detection_checkpoint(self.csv)
        self.assertEqual(self.csv.read_bytes(), b"previous completed output")
        self.assertTrue(wand_checkpoint_path(self.csv).exists())
        self.assertNotEqual(self.csv, detection_resume_path(self.csv))
        self.wand.wand_data_filtered = {0: {3: [[1, 2, 3, .8], [2, 3, 4, .9]]}}
        self.wand.wand_points = self.wand.wand_data_filtered.copy()
        self.assertFalse(self.wand.export_wand_data(self.csv, selected_frames=set())[0])
        self.assertEqual(self.csv.read_bytes(), b"previous completed output")
        with patch("os.replace", side_effect=OSError("publish failed")):
            self.assertFalse(self.wand.export_wand_data(self.csv)[0])
        self.assertEqual(self.csv.read_bytes(), b"previous completed output")
        self.assertEqual(set(self.directory.iterdir()), {self.csv, wand_checkpoint_path(self.csv)})

    def test_resumed_detection_does_not_publish_overlapping_radius_bands(self):
        path = self.directory / "frame.png"
        cv2.imencode(".png", np.zeros((8, 8), dtype=np.uint8))[1].tofile(path)
        views = {c: [str(path)] * 180 for c in (0, 1)}
        self.wand.wand_data_raw = {
            i: {c: [[1, 2, 70 + 4 * np.sin(i), 0.1], [5, 6, 72 + 4 * np.cos(i), 0.9]]
                for c in views} for i in range(180)}
        self.wand.wand_points = {0: {0: [[0, 0]], 1: [[0, 0]]}}
        self.csv.write_bytes(b"previous completed output")
        generator = self.wand.detect_wand_points_generator(
            views, "dark", 20, 200, .85, self.csv, resume=True)
        with self.assertRaisesRegex(ValueError, "Small/Large"):
            list(generator)
        self.assertFalse(self.wand.wand_points)
        self.assertEqual(self.csv.read_bytes(), b"previous completed output")
        self.assertTrue(wand_checkpoint_path(self.csv).is_file())


if __name__ == "__main__":
    unittest.main()
