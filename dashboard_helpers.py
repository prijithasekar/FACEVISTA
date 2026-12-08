"""Reusable backend helpers for the FACEVISTA Streamlit dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from attendance_db import AttendanceStore
from face_detection import FaceDetector, draw_detections
from face_recognition import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DATASET_DIR,
    DEFAULT_LABELS_PATH,
    DEFAULT_MODEL_PATH,
    IMAGE_EXTENSIONS,
    FaceRecognizer,
)
from face_tracking import FaceTrackerManager, TrackedFace, draw_tracked_faces
from main import load_optional_recognizer


@dataclass(frozen=True)
class FrameTelemetry:
    """Per-frame summary produced for live dashboard metrics."""

    faces_detected: int
    recognized_names: List[str]
    unknown_count: int
    track_ids: List[int]
    newly_logged_names: List[str]
    detections: List[Dict[str, Any]]


def get_registered_users(dataset_dir: Path = DEFAULT_DATASET_DIR) -> List[Dict[str, Any]]:
    """Inspect local dataset/<person_name>/ folders and return user metadata."""
    root = Path(dataset_dir)
    if not root.exists():
        return []

    users: List[Dict[str, Any]] = []
    person_dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    for person_dir in person_dirs:
        images = sorted(
            [
                p
                for p in person_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )
        users.append(
            {
                "name": person_dir.name,
                "path": person_dir,
                "sample_count": len(images),
                "sample_paths": images,
            }
        )
    return users


def get_model_status(
    model_path: Path = DEFAULT_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
) -> Dict[str, Any]:
    """Return local LBPH model availability and registered label names."""
    model_exists = Path(model_path).exists()
    labels_exists = Path(labels_path).exists()
    labels: List[str] = []

    if labels_exists:
        try:
            raw = json.loads(Path(labels_path).read_text(encoding="utf-8"))
            labels = [str(raw[k]) for k in sorted(raw.keys(), key=lambda x: int(x))]
        except (ValueError, OSError):
            labels = []

    return {
        "trained": model_exists and labels_exists,
        "labels": labels,
        "model_path": str(model_path),
    }


def overlay_fps_banner(
    frame: np.ndarray,
    fps: float,
    status_text: str,
) -> np.ndarray:
    """Draw a compact dark status bar with FPS and summary text on top of a frame."""
    annotated = frame.copy()
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (18, 24, 34), -1)
    cv2.putText(
        annotated,
        f"FPS: {fps:.1f} | {status_text}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return annotated


def process_detection_frame(
    frame: np.ndarray,
    detector: FaceDetector,
    fps: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """Run Haar Cascade detection on one frame and return annotated BGR image + count."""
    boxes = detector.detect(frame)
    annotated = draw_detections(
        frame,
        boxes,
        labels=[f"Face {i + 1}" for i in range(len(boxes))],
    )
    annotated = overlay_fps_banner(annotated, fps, f"Faces Detected: {len(boxes)}")
    return annotated, len(boxes)


def process_tracked_frame(
    frame: np.ndarray,
    detector: FaceDetector,
    tracker_manager: FaceTrackerManager,
    recognizer: Optional[FaceRecognizer] = None,
    attendance_store: Optional[AttendanceStore] = None,
    cooldown_seconds: int = 60,
    fps: float = 0.0,
    source_name: str = "streamlit",
) -> Tuple[np.ndarray, FrameTelemetry]:
    """Run tracking + optional recognition + consent-gated SQLite attendance logging."""
    tracked_faces: List[TrackedFace] = tracker_manager.update(
        frame, detector, recognizer=recognizer
    )

    recognized_names: List[str] = []
    unknown_count = 0
    track_ids: List[int] = []
    newly_logged_names: List[str] = []
    detections_info: List[Dict[str, Any]] = []

    for track in tracked_faces:
        track_ids.append(track.track_id)
        if track.recognition is None:
            identity = "Tracked Face"
            confidence_str = "-"
            status = "Tracking"
        elif track.recognition.is_match:
            identity = track.recognition.name
            confidence_str = f"{track.recognition.confidence:.1f}"
            recognized_names.append(identity)
            logged = False
            if attendance_store is not None:
                logged = attendance_store.log_attendance(
                    person_name=identity,
                    confidence=track.recognition.confidence,
                    track_id=track.track_id,
                    source=source_name,
                    cooldown_seconds=cooldown_seconds,
                )
            if logged:
                newly_logged_names.append(identity)
            if attendance_store is not None and attendance_store.get_user_consent(identity):
                status = "Logged" if logged else "Consented (Cooldown)"
            else:
                status = "Recognized (No Consent)"
        else:
            identity = "Unknown"
            confidence_str = f"{track.recognition.confidence:.1f}"
            unknown_count += 1
            status = "Unregistered / Unknown"

        detections_info.append(
            {
                "Track ID": track.track_id,
                "Identity": identity,
                "LBPH Distance": confidence_str,
                "Status": status,
            }
        )

    annotated = draw_tracked_faces(frame, tracked_faces)
    if recognizer is not None:
        summary = (
            f"Tracks: {len(tracked_faces)} | "
            f"Recognized: {len(recognized_names)} | Unknown: {unknown_count}"
        )
    else:
        summary = f"Active Tracks: {len(tracked_faces)}"
    annotated = overlay_fps_banner(annotated, fps, summary)

    telemetry = FrameTelemetry(
        faces_detected=len(tracked_faces),
        recognized_names=recognized_names,
        unknown_count=unknown_count,
        track_ids=track_ids,
        newly_logged_names=newly_logged_names,
        detections=detections_info,
    )
    return annotated, telemetry


def load_dashboard_recognizer(
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    model_path: Path = DEFAULT_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
) -> Optional[FaceRecognizer]:
    """Reuse main.load_optional_recognizer for the dashboard."""
    return load_optional_recognizer(
        model_path=model_path,
        labels_path=labels_path,
        threshold=threshold,
    )
