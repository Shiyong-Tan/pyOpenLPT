import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from gui.views.tracking_settings_view import TrackingSettingsView


class InitialVoxelScale(unittest.TestCase):
    def test_initial_span_manual_override_and_next_x_edit(self):
        app = QApplication.instance() or QApplication([])
        view = TrackingSettingsView()
        self.assertEqual((view.vol_x_min.value(), view.vol_x_max.value()), (-200, 200))
        self.assertEqual(view.voxel_spin.value(), .4)
        view.voxel_spin.setValue(.083)
        view.vol_y_min.setValue(-50)
        self.assertEqual(view.voxel_spin.value(), .083)
        view.vol_x_min.setValue(-5)
        view.vol_x_max.setValue(5)
        self.assertEqual(view.voxel_spin.value(), .01)
