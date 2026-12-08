"""Streamlit AppTest verification for FACEVISTA dashboard pages and error handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from attendance_db import AttendanceStore
import app as dashboard_app


class TestStreamlitDashboardUI(unittest.TestCase):
    def test_all_pages_render_and_camera_error_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            temp_store = AttendanceStore(db_path=Path(tmp) / "test.db")
            app_path = Path(__file__).resolve().parent.parent / "app.py"

            with patch("attendance_db.AttendanceStore", return_value=temp_store):
                at = AppTest.from_file(str(app_path), default_timeout=25).run()
                self.assertEqual(len(at.exception), 0)

                pages = [
                    "Home Dashboard",
                    "Live Face Detection",
                    "Face Recognition",
                    "Face Tracking",
                    "Registered Users",
                    "Attendance History",
                ]
                for page_name in pages:
                    at.sidebar.radio[0].set_value(page_name).run()
                    self.assertEqual(
                        len(at.exception),
                        0,
                        f"Unexpected exception on page '{page_name}': {at.exception}",
                    )

                at.sidebar.radio[0].set_value("Live Face Detection").run()
                self.assertTrue(any("STOPPED" in c.value for c in at.caption))

                with patch(
                    "face_detection.open_video_source",
                    side_effect=RuntimeError("No camera device"),
                ):
                    at.button[0].click().run()
                self.assertEqual(len(at.exception), 0)
                self.assertGreaterEqual(len(at.error), 1)
                self.assertFalse(at.session_state["camera_running"])
                self.assertEqual(at.session_state["camera_status"], "ERROR")
                self.assertFalse(any("LIVE" in c.value for c in at.caption))

    def test_session_camera_lifecycle_no_duplicates_and_stop_release(self) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, np.zeros((240, 320, 3), dtype=np.uint8))

        dashboard_app._ACTIVE_CAMERAS.clear()
        fake_state = {
            "session_id": "sess-1",
            "active_cap": None,
            "active_camera_index": None,
        }
        with (
            patch.object(dashboard_app.st, "session_state", fake_state),
            patch.object(dashboard_app, "open_video_source", return_value=mock_cap) as open_mock,
        ):
            # First acquisition opens camera once
            cap1 = dashboard_app._acquire_session_camera(0)
            self.assertIs(cap1, mock_cap)
            open_mock.assert_called_once_with(0)

            # Rerun within same session reuses existing handle (no duplicate open)
            cap2 = dashboard_app._acquire_session_camera(0)
            self.assertIs(cap2, mock_cap)
            open_mock.assert_called_once_with(0)

            # Different session attempting to open Camera 0 is blocked clearly
            other_state = {
                "session_id": "sess-2",
                "active_cap": None,
                "active_camera_index": None,
            }
            with patch.object(dashboard_app.st, "session_state", other_state):
                with self.assertRaises(RuntimeError) as ctx:
                    dashboard_app._acquire_session_camera(0)
                self.assertIn("already in use", str(ctx.exception))

            # Stop Camera releases handle and clears registry
            dashboard_app._release_session_camera()
            mock_cap.release.assert_called_once()
            self.assertIsNone(fake_state["active_cap"])
            self.assertEqual(dashboard_app._ACTIVE_CAMERAS, {})


if __name__ == "__main__":
    unittest.main()
