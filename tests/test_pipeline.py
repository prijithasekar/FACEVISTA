"""Automated unit and integration tests for ML face project."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from face_detection import (
    BoundingBox,
    FaceDetector,
    draw_detections,
    extract_face_roi,
    filter_duplicate_boxes,
    open_video_source,
    run_detection_demo,
)
from face_recognition import (
    FaceRecognizer,
    collect_face_samples,
    load_dataset,
    sanitize_person_name,
    train_lbph_model,
)
from face_tracking import (
    FaceTrackerManager,
    centroid_distance,
    clamp_box,
    compute_iou,
    draw_tracked_faces,
)
from main import main as cli_main
from main import run_pipeline


def _make_person_pattern(seed_offset: int, size: int = 200) -> np.ndarray:
    """Create a deterministic textured grayscale pattern simulating unique facial features."""
    img = np.full((size, size), 120, dtype=np.uint8)
    if seed_offset == 0:
        cv2.circle(img, (65, 70), 18, 30, -1)
        cv2.circle(img, (135, 70), 18, 30, -1)
        cv2.rectangle(img, (75, 130), (125, 150), 40, -1)
        cv2.line(img, (100, 75), (100, 120), 210, 5)
    else:
        cv2.rectangle(img, (45, 55), (85, 85), 220, -1)
        cv2.rectangle(img, (115, 55), (155, 85), 220, -1)
        cv2.circle(img, (100, 145), 22, 20, 4)
        cv2.line(img, (50, 115), (150, 115), 35, 4)
    return img


class _SequenceDetector(FaceDetector):
    """Deterministic detector returning a moving box sequence for tracking/pipeline tests."""

    def __init__(self, frame_boxes: list[list[BoundingBox]]) -> None:
        super().__init__()
        self._frame_boxes = frame_boxes
        self._index = 0

    def detect(self, frame: np.ndarray) -> list[BoundingBox]:
        if self._index < len(self._frame_boxes):
            boxes = self._frame_boxes[self._index]
        else:
            boxes = []
        self._index += 1
        return boxes


class TestFaceProject(unittest.TestCase):
    def test_detector_initialization_and_roi(self) -> None:
        detector = FaceDetector()
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(blank), [])

        roi = extract_face_roi(blank, (10, 20, 80, 80), target_size=(200, 200))
        self.assertEqual(roi.shape, (200, 200))

        annotated = draw_detections(blank, [(10, 20, 80, 80)], labels=["Person"])
        self.assertEqual(annotated.shape, blank.shape)
        self.assertGreater(int(annotated.sum()), 0)

    def test_open_video_source_uses_dshow_and_validates_frames(self) -> None:
        valid_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, valid_frame)

        with patch("face_detection.cv2.VideoCapture", return_value=mock_cap) as vc_mock:
            cap = open_video_source("0")
            self.assertIs(cap, mock_cap)
            vc_mock.assert_called_once_with(0, cv2.CAP_DSHOW)
            mock_cap.read.assert_called_once()

        closed_cap = MagicMock()
        closed_cap.isOpened.return_value = False
        with patch("face_detection.cv2.VideoCapture", return_value=closed_cap) as vc_closed:
            with self.assertRaises(RuntimeError):
                open_video_source(0)
            self.assertEqual(vc_closed.call_count, 2)
            self.assertEqual(closed_cap.release.call_count, 2)

        empty_frame_cap = MagicMock()
        empty_frame_cap.isOpened.return_value = True
        empty_frame_cap.read.return_value = (False, None)
        with patch("face_detection.cv2.VideoCapture", return_value=empty_frame_cap) as vc_empty:
            with self.assertRaises(RuntimeError):
                open_video_source(0)
            self.assertEqual(vc_empty.call_count, 2)
            self.assertEqual(empty_frame_cap.release.call_count, 2)

        # Safe fallback: CAP_DSHOW fails once, CAP_MSMF succeeds
        dshow_fail = MagicMock()
        dshow_fail.isOpened.return_value = False
        msmf_ok = MagicMock()
        msmf_ok.isOpened.return_value = True
        msmf_ok.read.return_value = (True, valid_frame)
        with patch("face_detection.cv2.VideoCapture", side_effect=[dshow_fail, msmf_ok]) as vc_fb:
            cap_fb = open_video_source(0)
            self.assertIs(cap_fb, msmf_ok)
            self.assertEqual(
                [c.args for c in vc_fb.call_args_list],
                [(0, cv2.CAP_DSHOW), (0, cv2.CAP_MSMF)],
            )
            dshow_fail.release.assert_called_once()

    def test_run_detection_demo_handles_failed_frame_and_releases(self) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = [
            (True, np.zeros((240, 320, 3), dtype=np.uint8)),
            (False, None),
        ]
        with patch("face_detection.open_video_source", return_value=mock_cap):
            run_detection_demo(source=0, show_window=False)
        mock_cap.release.assert_called_once()

    def test_lbph_training_and_recognition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_dir = tmp_path / "dataset"
            model_path = tmp_path / "trainer" / "trainer.yml"
            labels_path = tmp_path / "trainer" / "labels.json"

            alice_dir = dataset_dir / sanitize_person_name("Alice Smith")
            bob_dir = dataset_dir / sanitize_person_name("Bob")
            alice_dir.mkdir(parents=True)
            bob_dir.mkdir(parents=True)

            alice_base = _make_person_pattern(0)
            bob_base = _make_person_pattern(1)
            for i in range(5):
                cv2.imwrite(str(alice_dir / f"a_{i}.jpg"), np.clip(alice_base + i, 0, 255).astype(np.uint8))
                cv2.imwrite(str(bob_dir / f"b_{i}.jpg"), np.clip(bob_base + i, 0, 255).astype(np.uint8))

            label_map = train_lbph_model(
                dataset_dir=dataset_dir,
                model_path=model_path,
                labels_path=labels_path,
            )
            self.assertEqual(set(label_map.values()), {"Alice_Smith", "Bob"})
            self.assertTrue(model_path.exists())
            self.assertTrue(labels_path.exists())

            recognizer = FaceRecognizer(
                model_path=model_path,
                labels_path=labels_path,
                confidence_threshold=80.0,
            )
            res_alice = recognizer.predict_roi(alice_base)
            res_bob = recognizer.predict_roi(bob_base)
            self.assertTrue(res_alice.is_match)
            self.assertEqual(res_alice.name, "Alice_Smith")
            self.assertTrue(res_bob.is_match)
            self.assertEqual(res_bob.name, "Bob")

    def test_tracking_geometry_and_multi_frame_ids(self) -> None:
        self.assertAlmostEqual(compute_iou((0, 0, 50, 50), (0, 0, 50, 50)), 1.0)
        self.assertAlmostEqual(compute_iou((0, 0, 50, 50), (100, 100, 50, 50)), 0.0)
        self.assertAlmostEqual(centroid_distance((0, 0, 20, 20), (30, 40, 20, 20)), 50.0)
        self.assertIsNone(clamp_box((-50, -50, 10, 10), (240, 320, 3)))

        for tracker_type in ("CSRT", "KCF", "CENTROID"):
            manager = FaceTrackerManager(tracker_type=tracker_type, detect_interval=3)
            frames = []
            boxes_seq: list[list[BoundingBox]] = []
            for idx in range(9):
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                x = 40 + idx * 6
                cv2.rectangle(frame, (x, 60), (x + 60, 120), (200, 200, 200), -1)
                cv2.circle(frame, (x + 20, 80), 6, (20, 20, 20), -1)
                cv2.circle(frame, (x + 40, 80), 6, (20, 20, 20), -1)
                frames.append(frame)
                boxes_seq.append([(x, 60, 60, 60)])

            detector = _SequenceDetector(boxes_seq)
            seen_ids: set[int] = set()
            for frame in frames:
                tracked = manager.update(frame, detector)
                self.assertEqual(len(tracked), 1)
                seen_ids.add(tracked[0].track_id)
                drawn = draw_tracked_faces(frame, tracked)
                self.assertEqual(drawn.shape, frame.shape)

            self.assertEqual(seen_ids, {1})

    def test_collect_and_full_pipeline_on_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video_path = tmp_path / "sample.avi"
            out_video = tmp_path / "annotated.mp4"
            dataset_dir = tmp_path / "dataset"
            model_path = tmp_path / "trainer" / "trainer.yml"
            labels_path = tmp_path / "trainer" / "labels.json"

            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (320, 240))
            self.assertTrue(writer.isOpened())

            pattern_bgr = cv2.cvtColor(_make_person_pattern(0, size=100), cv2.COLOR_GRAY2BGR)
            boxes_per_frame: list[list[BoundingBox]] = []
            for idx in range(10):
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                x = 60 + idx * 4
                y = 60
                frame[y : y + 100, x : x + 100] = pattern_bgr
                writer.write(frame)
                boxes_per_frame.append([(x, y, 100, 100)])
            writer.release()

            saved_dir = collect_face_samples(
                person_name="Alice",
                dataset_dir=dataset_dir,
                num_samples=5,
                source=str(video_path),
                detector=_SequenceDetector(boxes_per_frame),
                show_window=False,
            )
            self.assertEqual(len(list(saved_dir.glob("*.jpg"))), 5)

            cli_main(
                [
                    "train",
                    "--dataset",
                    str(dataset_dir),
                    "--model",
                    str(model_path),
                    "--labels",
                    str(labels_path),
                ]
            )
            self.assertTrue(model_path.exists())

            with patch("main.FaceDetector", return_value=_SequenceDetector(boxes_per_frame)):
                summary = run_pipeline(
                    source=str(video_path),
                    tracker_type="CSRT",
                    detect_interval=3,
                    threshold=80.0,
                    model_path=model_path,
                    labels_path=labels_path,
                    output_path=out_video,
                    show_window=False,
                )

            self.assertEqual(summary["frames_processed"], 10)
            self.assertEqual(summary["unique_track_ids"], [1])
            self.assertEqual(summary["recognized_names"], ["Alice"])
            self.assertTrue(out_video.exists())
            self.assertGreater(out_video.stat().st_size, 0)

    def test_cli_collect_40_samples_and_press_q_to_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[60:160, 100:200] = cv2.cvtColor(_make_person_pattern(0, size=100), cv2.COLOR_GRAY2BGR)

            mock_cap = MagicMock()
            mock_cap.isOpened.return_value = True
            mock_cap.read.return_value = (True, frame)

            stub_detector = _SequenceDetector([[(100, 60, 100, 100)] for _ in range(50)])
            with (
                patch("face_recognition.open_video_source", return_value=mock_cap) as open_mock,
                patch("face_recognition.FaceDetector", return_value=stub_detector),
                patch("face_recognition.cv2.imshow"),
                patch("face_recognition.cv2.waitKey", return_value=1),
                patch("face_recognition.cv2.getWindowProperty", return_value=1.0),
                patch("face_recognition.cv2.destroyAllWindows"),
            ):
                saved_dir = collect_face_samples(
                    person_name="Prijitha",
                    dataset_dir=dataset_dir,
                    num_samples=40,
                    source=0,
                    detector=stub_detector,
                    show_window=True,
                    capture_interval=0.0,
                )

            open_mock.assert_called_once_with(0)
            mock_cap.release.assert_called_once()
            self.assertEqual(saved_dir, dataset_dir / "Prijitha")
            self.assertEqual(len(list(saved_dir.glob("*.jpg"))), 40)

            # Verify CLI collect invokes collect_face_samples with name="Prijitha", num_samples=40, source="0"
            with patch("main.collect_face_samples", return_value=saved_dir) as cli_collect_mock:
                cli_main(["collect", "--name", "Prijitha", "--dataset", str(dataset_dir)])
            cli_collect_mock.assert_called_once_with(
                person_name="Prijitha",
                dataset_dir=dataset_dir,
                num_samples=40,
                source="0",
                show_window=True,
            )

            # Verify pressing 'q' stops collection early and releases webcam
            stop_cap = MagicMock()
            stop_cap.isOpened.return_value = True
            stop_cap.read.return_value = (True, frame)
            stop_dir = Path(tmp) / "dataset_stop"
            with (
                patch("face_recognition.open_video_source", return_value=stop_cap),
                patch(
                    "face_recognition.FaceDetector",
                    return_value=_SequenceDetector([[(100, 60, 100, 100)] for _ in range(10)]),
                ),
                patch("face_recognition.cv2.imshow"),
                patch("face_recognition.cv2.waitKey", side_effect=[1, ord("q")]),
                patch("face_recognition.cv2.getWindowProperty", return_value=1.0),
                patch("face_recognition.cv2.destroyAllWindows"),
            ):
                result_dir = collect_face_samples(
                    person_name="Prijitha",
                    dataset_dir=stop_dir,
                    num_samples=40,
                    source=0,
                    show_window=True,
                    capture_interval=0.0,
                )

            stop_cap.release.assert_called_once()
            self.assertEqual(len(list(result_dir.glob("*.jpg"))), 2)

    def test_load_dataset_recursive_and_empty_folder_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            (dataset_dir / "EmptyPerson").mkdir(parents=True)

            with self.assertRaises(ValueError) as ctx:
                load_dataset(dataset_dir=dataset_dir)
            self.assertIn("EmptyPerson", str(ctx.exception))

            nested_dir = dataset_dir / "Prijitha" / "session_1"
            nested_dir.mkdir(parents=True)
            img = _make_person_pattern(0)
            cv2.imwrite(str(nested_dir / "sample_01.png"), img)
            cv2.imwrite(str(nested_dir / "sample_02.jpg"), img)

            faces, labels, label_map = load_dataset(dataset_dir=dataset_dir)
            self.assertEqual(len(faces), 2)
            self.assertEqual(labels, [0, 0])
            self.assertEqual(label_map, {0: "Prijitha"})

    def test_collect_zero_samples_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            empty_cap = MagicMock()
            empty_cap.isOpened.return_value = True
            empty_cap.read.side_effect = [(True, blank), (False, None)]

            with (
                patch("face_recognition.open_video_source", return_value=empty_cap),
                patch("face_recognition.FaceDetector", return_value=_SequenceDetector([])),
            ):
                with self.assertRaises(RuntimeError):
                    collect_face_samples(
                        person_name="Prijitha",
                        dataset_dir=dataset_dir,
                        num_samples=40,
                        source=0,
                        show_window=False,
                    )
            empty_cap.release.assert_called_once()

    def test_duplicate_bounding_box_and_chin_filtering(self) -> None:
        raw_boxes = [
            (100, 60, 120, 120),   # Real face 1
            (108, 66, 115, 115),   # Overlapping duplicate of face 1
            (130, 130, 55, 45),    # Mouth sub-box contained in face 1
            (132, 165, 58, 52),    # Chin/neck false positive below face 1
            (20, 20, 160, 40),     # Bad aspect ratio outlier
            (360, 70, 110, 110),   # Genuine second face
        ]
        filtered = filter_duplicate_boxes(raw_boxes, frame_shape=(480, 640, 3))
        self.assertEqual(filtered, [(100, 60, 120, 120), (360, 70, 110, 110)])

    def test_tracking_id_stability_and_pruning(self) -> None:
        manager = FaceTrackerManager(
            tracker_type="KCF",
            detect_interval=2,
            max_missing_frames=2,
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (80, 60), (160, 140), (210, 210, 210), -1)
        cv2.circle(frame, (105, 90), 8, (20, 20, 20), -1)
        cv2.circle(frame, (135, 90), 8, (20, 20, 20), -1)

        detector = _SequenceDetector(
            [
                [(80, 60, 80, 80)],
                [(85, 62, 82, 82), (90, 65, 76, 76)],  # Shifted + overlapping stray box
                [],  # Face disappears (frames_missing=1)
                [],  # Face still missing (frames_missing=2)
                [],  # Pruned (> max_missing_frames=2)
            ]
        )
        t0 = manager.update(frame, detector)
        self.assertEqual([t.track_id for t in t0], [1])
        t1 = manager.update(frame, detector)  # KCF step
        self.assertEqual([t.track_id for t in t1], [1])
        t2 = manager.update(frame, detector)  # Detect step with shifted + overlapping box
        self.assertEqual([t.track_id for t in t2], [1])

        # Advance through missing detections until pruned
        for _ in range(6):
            res = manager.update(frame, detector)
        self.assertEqual(res, [])


if __name__ == "__main__":
    unittest.main()
