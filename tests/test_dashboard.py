"""Automated tests for FACEVISTA attendance database, dashboard helpers, and UI."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from attendance_db import AttendanceStore
from dashboard_helpers import (
    get_model_status,
    get_registered_users,
    process_detection_frame,
    process_tracked_frame,
)
from face_detection import FaceDetector
from face_recognition import FaceRecognizer, RecognitionResult, train_lbph_model
from face_tracking import FaceTrackerManager


def _make_face_pattern(seed_offset: int, size: int = 200) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    scale = 200.0 / float(size)
    sx = xs * scale
    sy = ys * scale
    if seed_offset == 0:
        img = ((np.sin(sx * 0.14) + np.cos(sy * 0.14)) * 35 + 125).astype(np.uint8)
        cv2.circle(img, (int(65 / scale), int(70 / scale)), max(4, int(18 / scale)), 30, -1)
        cv2.circle(img, (int(135 / scale), int(70 / scale)), max(4, int(18 / scale)), 30, -1)
        cv2.rectangle(
            img,
            (int(75 / scale), int(130 / scale)),
            (int(125 / scale), int(150 / scale)),
            40,
            -1,
        )
    else:
        img = ((np.sin(sx * 0.42 + 1.2) - np.cos(sy * 0.37)) * 45 + 128).astype(np.uint8)
        cv2.rectangle(
            img,
            (int(45 / scale), int(55 / scale)),
            (int(85 / scale), int(85 / scale)),
            220,
            -1,
        )
        cv2.rectangle(
            img,
            (int(115 / scale), int(55 / scale)),
            (int(155 / scale), int(85 / scale)),
            220,
            -1,
        )
        cv2.circle(img, (int(100 / scale), int(145 / scale)), max(4, int(22 / scale)), 20, 4)
    return img


class _StubDetector(FaceDetector):
    def __init__(self, boxes: list[tuple[int, int, int, int]]) -> None:
        super().__init__()
        self._boxes = boxes

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        return list(self._boxes)


class TestAttendanceAndDashboard(unittest.TestCase):
    def test_sqlite_consent_and_attendance_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "facevista.db"
            store = AttendanceStore(db_path=db_path)
            store.sync_registered_users(["Prijitha", "Bob"])

            # Consent is opt-in by default
            self.assertFalse(store.get_user_consent("Prijitha"))
            self.assertFalse(store.log_attendance("Prijitha", confidence=35.0, track_id=1))
            self.assertFalse(store.log_attendance("Unknown", confidence=95.0, track_id=2))

            # Grant consent to Prijitha only
            store.set_user_consent("Prijitha", True)
            self.assertTrue(store.get_user_consent("Prijitha"))
            self.assertFalse(store.get_user_consent("Bob"))

            t0 = datetime(2026, 12, 3, 10, 0, 0)
            self.assertTrue(
                store.log_attendance(
                    "Prijitha",
                    confidence=41.2,
                    track_id=1,
                    cooldown_seconds=60,
                    timestamp=t0,
                )
            )
            # Within 60s cooldown -> skipped
            self.assertFalse(
                store.log_attendance(
                    "Prijitha",
                    confidence=40.0,
                    track_id=1,
                    cooldown_seconds=60,
                    timestamp=t0 + timedelta(seconds=30),
                )
            )
            # After cooldown -> logged
            self.assertTrue(
                store.log_attendance(
                    "Prijitha",
                    confidence=39.5,
                    track_id=1,
                    cooldown_seconds=60,
                    timestamp=t0 + timedelta(seconds=65),
                )
            )
            # Non-consenting user still blocked
            self.assertFalse(
                store.log_attendance("Bob", confidence=42.0, track_id=2, timestamp=t0)
            )

            records = store.get_attendance_records(person_name="Prijitha")
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["person_name"], "Prijitha")

    def test_dashboard_helpers_detection_tracking_recognition_and_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_dir = tmp_path / "dataset"
            model_path = tmp_path / "trainer" / "trainer.yml"
            labels_path = tmp_path / "trainer" / "labels.json"
            db_path = tmp_path / "facevista.db"

            p_dir = dataset_dir / "Prijitha"
            p_dir.mkdir(parents=True)
            known_pattern = _make_face_pattern(0)
            for i in range(4):
                cv2.imwrite(str(p_dir / f"p_{i}.jpg"), np.clip(known_pattern + i, 0, 255).astype(np.uint8))

            users = get_registered_users(dataset_dir=dataset_dir)
            self.assertEqual(len(users), 1)
            self.assertEqual(users[0]["name"], "Prijitha")
            self.assertEqual(users[0]["sample_count"], 4)

            self.assertFalse(get_model_status(model_path=model_path, labels_path=labels_path)["trained"])
            train_lbph_model(dataset_dir=dataset_dir, model_path=model_path, labels_path=labels_path)
            status = get_model_status(model_path=model_path, labels_path=labels_path)
            self.assertTrue(status["trained"])
            self.assertEqual(status["labels"], ["Prijitha"])

            recognizer = FaceRecognizer(
                model_path=model_path,
                labels_path=labels_path,
                confidence_threshold=80.0,
            )
            store = AttendanceStore(db_path=db_path)
            store.sync_registered_users(["Prijitha"])
            store.set_user_consent("Prijitha", True)

            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[20:220, 60:260] = cv2.cvtColor(_make_face_pattern(0, size=200), cv2.COLOR_GRAY2BGR)
            detector = _StubDetector([(60, 20, 200, 200)])

            det_img, det_count = process_detection_frame(frame, detector, fps=24.0)
            self.assertEqual(det_count, 1)
            self.assertEqual(det_img.shape, frame.shape)

            tracker = FaceTrackerManager(tracker_type="CSRT", detect_interval=5)
            rec_img, telemetry = process_tracked_frame(
                frame=frame,
                detector=detector,
                tracker_manager=tracker,
                recognizer=recognizer,
                attendance_store=store,
                cooldown_seconds=60,
                fps=24.0,
            )
            self.assertEqual(rec_img.shape, frame.shape)
            self.assertEqual(telemetry.faces_detected, 1)
            self.assertEqual(telemetry.track_ids, [1])
            self.assertEqual(telemetry.recognized_names, ["Prijitha"])
            self.assertEqual(telemetry.newly_logged_names, ["Prijitha"])
            self.assertEqual(len(store.get_attendance_records()), 1)

    def test_unknown_face_rejection_and_multi_face_together(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_dir = tmp_path / "dataset"
            model_path = tmp_path / "trainer" / "trainer.yml"
            labels_path = tmp_path / "trainer" / "labels.json"
            db_path = tmp_path / "facevista.db"

            p_dir = dataset_dir / "Prijitha"
            p_dir.mkdir(parents=True)
            known_img = _make_face_pattern(0)
            for i in range(4):
                cv2.imwrite(str(p_dir / f"p_{i}.jpg"), np.clip(known_img + i, 0, 255).astype(np.uint8))

            train_lbph_model(dataset_dir=dataset_dir, model_path=model_path, labels_path=labels_path)
            recognizer = FaceRecognizer(
                model_path=model_path,
                labels_path=labels_path,
                confidence_threshold=58.0,
            )
            self.assertEqual(recognizer.num_classes, 1)

            # Low-texture blank ROI must be rejected as Unknown
            blank_roi = np.full((200, 200), 120, dtype=np.uint8)
            blank_res = recognizer.predict_roi(blank_roi)
            self.assertFalse(blank_res.is_match)
            self.assertEqual(blank_res.name, "Unknown")

            # Unregistered pattern must be rejected as Unknown
            unknown_res = recognizer.predict_roi(_make_face_pattern(1))
            self.assertFalse(unknown_res.is_match)
            self.assertEqual(unknown_res.name, "Unknown")

            store = AttendanceStore(db_path=db_path)
            store.sync_registered_users(["Prijitha"])
            store.set_user_consent("Prijitha", True)

            frame = np.zeros((240, 480, 3), dtype=np.uint8)
            frame[20:220, 20:220] = cv2.cvtColor(_make_face_pattern(0, size=200), cv2.COLOR_GRAY2BGR)
            frame[20:220, 250:450] = cv2.cvtColor(_make_face_pattern(1, size=200), cv2.COLOR_GRAY2BGR)
            detector = _StubDetector([(20, 20, 200, 200), (250, 20, 200, 200)])
            tracker = FaceTrackerManager(tracker_type="KCF", detect_interval=5)

            annotated, telemetry = process_tracked_frame(
                frame=frame,
                detector=detector,
                tracker_manager=tracker,
                recognizer=recognizer,
                attendance_store=store,
                cooldown_seconds=60,
                fps=30.0,
            )
            self.assertEqual(annotated.shape, frame.shape)
            self.assertEqual(telemetry.faces_detected, 2)
            self.assertEqual(telemetry.track_ids, [1, 2])
            self.assertEqual(telemetry.recognized_names, ["Prijitha"])
            self.assertEqual(telemetry.unknown_count, 1)
            self.assertEqual(telemetry.newly_logged_names, ["Prijitha"])
            records = store.get_attendance_records()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["person_name"], "Prijitha")

    def test_duplicate_identity_prevention_when_both_faces_below_threshold(self) -> None:
        class _BothMatchStubRecognizer:
            confidence_threshold = 50.0

            def __init__(self, distances: list[float]) -> None:
                self._distances = distances
                self._idx = 0

            def predict_box(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> RecognitionResult:
                dist = self._distances[self._idx % len(self._distances)]
                self._idx += 1
                return RecognitionResult(
                    label_id=0,
                    name="Prijitha",
                    confidence=dist,
                    is_match=dist <= self.confidence_threshold,
                )

        frame = np.zeros((240, 480, 3), dtype=np.uint8)
        detector = _StubDetector([(20, 20, 140, 140), (260, 20, 140, 140)])

        # Case A: Clear winner (27.0) vs weaker second face (45.0) -> only best stays Prijitha
        tracker_a = FaceTrackerManager(tracker_type="CENTROID", detect_interval=1)
        rec_a = _BothMatchStubRecognizer([27.0, 45.0])
        _, tel_a = process_tracked_frame(frame, detector, tracker_a, recognizer=rec_a)
        self.assertEqual(tel_a.faces_detected, 2)
        self.assertEqual(tel_a.recognized_names, ["Prijitha"])
        self.assertEqual(tel_a.unknown_count, 1)

        # Case B: Ambiguous borderline tie (44.0 vs 45.5) -> both demoted to Unknown
        tracker_b = FaceTrackerManager(tracker_type="CENTROID", detect_interval=1)
        rec_b = _BothMatchStubRecognizer([44.0, 45.5, 44.0, 45.5])
        process_tracked_frame(frame, detector, tracker_b, recognizer=rec_b)
        _, tel_b = process_tracked_frame(frame, detector, tracker_b, recognizer=rec_b)
        self.assertEqual(tel_b.recognized_names, [])
        self.assertEqual(tel_b.unknown_count, 2)

    def test_consecutive_frames_smoothing_and_lighting_tolerance(self) -> None:
        class _SequenceRecognizer:
            confidence_threshold = 50.0

            def __init__(self, seq: list[tuple[bool, float]]) -> None:
                self._seq = seq
                self._idx = 0

            def predict_box(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> RecognitionResult:
                is_match, dist = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                return RecognitionResult(
                    label_id=0 if is_match else None,
                    name="Prijitha" if is_match else "Unknown",
                    confidence=dist,
                    is_match=is_match,
                )

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detector = _StubDetector([(60, 40, 140, 140)])
        tracker = FaceTrackerManager(tracker_type="CENTROID", detect_interval=1)

        # Frame 1: borderline 46.0 -> Unknown (requires 2nd consistent hit)
        # Frame 2: borderline 44.0 -> confirmed Prijitha (2 hits, mean 45.0 <= 46.0)
        # Frame 3: unregistered 64.0 -> immediately Unknown (does not hold Prijitha)
        # Frame 4: strong enrolled 28.0 -> immediately Prijitha
        rec = _SequenceRecognizer(
            [(True, 46.0), (True, 44.0), (False, 64.0), (True, 28.0)]
        )
        _, t1 = process_tracked_frame(frame, detector, tracker, recognizer=rec)
        _, t2 = process_tracked_frame(frame, detector, tracker, recognizer=rec)
        _, t3 = process_tracked_frame(frame, detector, tracker, recognizer=rec)
        _, t4 = process_tracked_frame(frame, detector, tracker, recognizer=rec)

        self.assertEqual(t1.recognized_names, [])
        self.assertEqual(t1.unknown_count, 1)
        self.assertEqual(t2.recognized_names, ["Prijitha"])
        self.assertEqual(t3.recognized_names, [])
        self.assertEqual(t3.unknown_count, 1)
        self.assertEqual(t4.recognized_names, ["Prijitha"])


if __name__ == "__main__":
    unittest.main()
