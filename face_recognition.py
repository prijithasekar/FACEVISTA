"""Face dataset collection, LBPH training, and recognition module."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from face_detection import (
    BoundingBox,
    FaceDetector,
    draw_detections,
    extract_face_roi,
    open_video_source,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_TRAINER_DIR = PROJECT_ROOT / "trainer"
DEFAULT_MODEL_PATH = DEFAULT_TRAINER_DIR / "trainer.yml"
DEFAULT_LABELS_PATH = DEFAULT_TRAINER_DIR / "labels.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
FACE_ROI_SIZE: Tuple[int, int] = (200, 200)
DEFAULT_CONFIDENCE_THRESHOLD = 50.0
MIN_ROI_STD = 8.0
MIN_ROI_CONTRAST = 30.0


@dataclass(frozen=True)
class RecognitionResult:
    """Result returned by LBPH face recognition for a single face."""

    label_id: int | None
    name: str
    confidence: float
    is_match: bool

    def format_label(self) -> str:
        """Format a concise overlay string for video/image display."""
        if not self.is_match:
            return f"Unknown ({self.confidence:.1f})"
        return f"{self.name} ({self.confidence:.1f})"


def sanitize_person_name(name: str) -> str:
    """Normalize a person's name into a safe directory name."""
    cleaned = "_".join(name.strip().split())
    safe = "".join(ch for ch in cleaned if ch.isalnum() or ch in ("_", "-"))
    if not safe:
        raise ValueError("Person name must contain at least one alphanumeric character.")
    return safe


def _collection_instruction(captured: int, num_samples: int) -> str:
    """Return a pose/expression prompt based on collection progress."""
    progress = captured / max(1, num_samples)
    if progress < 0.25:
        return "Look straight at camera (neutral)"
    if progress < 0.50:
        return "Turn head slightly left and right"
    if progress < 0.75:
        return "Tilt head slightly up and down"
    return "Smile and vary your expression"


def collect_face_samples(
    person_name: str,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    num_samples: int = 40,
    source: str | int = 0,
    detector: FaceDetector | None = None,
    show_window: bool = True,
    capture_interval: float | None = None,
) -> Path:
    """Capture face samples from a video source into dataset/<person_name>/."""
    if num_samples <= 0:
        raise ValueError("num_samples must be greater than 0.")

    safe_name = sanitize_person_name(person_name)
    person_dir = Path(dataset_dir) / safe_name
    person_dir.mkdir(parents=True, exist_ok=True)

    existing_count = len(
        [p for p in person_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    )
    is_live_webcam = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
    interval = (
        capture_interval
        if capture_interval is not None
        else (0.3 if show_window and is_live_webcam else 0.0)
    )

    active_detector = detector or FaceDetector()
    cap = open_video_source(source)
    window_name = f"Collecting Samples: {safe_name} (Press Q to stop)"
    captured = 0
    last_capture_time = 0.0

    try:
        while captured < num_samples:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            boxes = active_detector.detect(frame)
            display = frame.copy()
            now = time.monotonic()

            if boxes:
                largest_box = max(boxes, key=lambda b: b[2] * b[3])
                if interval <= 0.0 or (now - last_capture_time) >= interval:
                    roi = extract_face_roi(frame, largest_box, target_size=FACE_ROI_SIZE)
                    sample_index = existing_count + captured + 1
                    sample_path = person_dir / f"{safe_name}_{sample_index:04d}.jpg"
                    if not cv2.imwrite(str(sample_path), roi):
                        raise RuntimeError(f"Failed to write face sample image: {sample_path}")
                    captured += 1
                    last_capture_time = now

                display = draw_detections(
                    display,
                    [largest_box],
                    labels=[f"{safe_name} ({captured}/{num_samples})"],
                )

            instruction = _collection_instruction(captured, num_samples)
            cv2.rectangle(display, (0, 0), (display.shape[1], 88), (20, 20, 20), -1)
            cv2.putText(
                display,
                f"Captured: {captured}/{num_samples} -> dataset/{safe_name}/",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                f"Tip: {instruction}",
                (10, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "Press Q to stop collection",
                (10, 76),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (100, 220, 255),
                1,
                cv2.LINE_AA,
            )

            if show_window:
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if cap.isOpened():
            cap.release()
        if show_window:
            cv2.destroyAllWindows()

    if captured == 0:
        raise RuntimeError(
            f"No face samples were captured for '{safe_name}'. "
            "Ensure a face is clearly visible in good lighting before stopping."
        )

    return person_dir


def load_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    target_size: Tuple[int, int] = FACE_ROI_SIZE,
) -> tuple[list[np.ndarray], list[int], Dict[int, str]]:
    """Load grayscale face images and numeric labels from dataset/<person_name>/."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    person_dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    if not person_dirs:
        raise ValueError(f"No person subdirectories found in dataset directory: {root}")

    faces: list[np.ndarray] = []
    labels: list[int] = []
    label_map: Dict[int, str] = {}
    empty_dirs: list[str] = []

    for person_dir in person_dirs:
        image_paths = sorted(
            [
                p
                for p in person_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )
        if not image_paths:
            empty_dirs.append(person_dir.name)
            continue

        label_id = len(label_map)
        loaded_for_person = 0
        for image_path in image_paths:
            img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape[:2] != (target_size[1], target_size[0]):
                img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
            faces.append(img)
            labels.append(label_id)
            loaded_for_person += 1

        if loaded_for_person > 0:
            label_map[label_id] = person_dir.name
        else:
            empty_dirs.append(person_dir.name)

    if not faces:
        details = f" Empty or unreadable folders: {', '.join(empty_dirs)}." if empty_dirs else ""
        raise ValueError(
            f"No valid training images found in dataset directory: {root}.{details}"
        )

    return faces, labels, label_map


def train_lbph_model(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
) -> Dict[int, str]:
    """Train an OpenCV LBPH recognizer and persist the model and label map."""
    faces, labels, label_map = load_dataset(dataset_dir)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels, dtype=np.int32))

    model_file = Path(model_path)
    labels_file = Path(labels_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    labels_file.parent.mkdir(parents=True, exist_ok=True)

    recognizer.write(str(model_file))
    serializable_labels = {str(k): v for k, v in label_map.items()}
    labels_file.write_text(json.dumps(serializable_labels, indent=2), encoding="utf-8")

    return label_map


class FaceRecognizer:
    """Loads a trained LBPH model and predicts identities for detected face ROIs."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        labels_path: Path = DEFAULT_LABELS_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        model_file = Path(model_path)
        labels_file = Path(labels_path)
        if not model_file.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_file}. Run training first."
            )
        if not labels_file.exists():
            raise FileNotFoundError(
                f"Label map not found at {labels_file}. Run training first."
            )

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.read(str(model_file))

        raw_labels = json.loads(labels_file.read_text(encoding="utf-8"))
        self.label_map: Dict[int, str] = {int(k): v for k, v in raw_labels.items()}
        self.confidence_threshold = confidence_threshold

    @property
    def num_classes(self) -> int:
        """Number of distinct identities present in the trained LBPH model."""
        return len(self.label_map)

    def predict_roi(self, gray_roi: np.ndarray) -> RecognitionResult:
        """Predict identity from a grayscale face ROI with confidence validation."""
        if gray_roi is None or gray_roi.size == 0 or min(gray_roi.shape[:2]) < 20:
            return RecognitionResult(
                label_id=None,
                name="Unknown",
                confidence=999.0,
                is_match=False,
            )

        if gray_roi.ndim == 3:
            gray_roi = cv2.cvtColor(gray_roi, cv2.COLOR_BGR2GRAY)
        if gray_roi.shape[:2] != (FACE_ROI_SIZE[1], FACE_ROI_SIZE[0]):
            gray_roi = cv2.resize(gray_roi, FACE_ROI_SIZE, interpolation=cv2.INTER_AREA)

        if (
            float(np.std(gray_roi)) < MIN_ROI_STD
            or float(int(gray_roi.max()) - int(gray_roi.min())) < MIN_ROI_CONTRAST
        ):
            return RecognitionResult(
                label_id=None,
                name="Unknown",
                confidence=999.0,
                is_match=False,
            )

        label_id, raw_confidence = self.recognizer.predict(gray_roi)
        confidence = float(raw_confidence)
        is_valid_distance = math.isfinite(confidence) and 0.0 <= confidence <= self.confidence_threshold
        is_match = is_valid_distance and label_id in self.label_map
        name = self.label_map.get(label_id, "Unknown") if is_match else "Unknown"
        return RecognitionResult(
            label_id=int(label_id) if is_match else None,
            name=name,
            confidence=confidence if math.isfinite(confidence) else 999.0,
            is_match=is_match,
        )

    def predict_box(self, frame: np.ndarray, box: BoundingBox) -> RecognitionResult:
        """Extract a face ROI from a frame using a bounding box and predict identity."""
        roi = extract_face_roi(frame, box, target_size=FACE_ROI_SIZE)
        return self.predict_roi(roi)


def run_recognition_demo(
    source: str | int = 0,
    model_path: Path = DEFAULT_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    show_window: bool = True,
) -> None:
    """Run real-time face detection and LBPH recognition on a video stream."""
    detector = FaceDetector()
    recognizer = FaceRecognizer(
        model_path=model_path,
        labels_path=labels_path,
        confidence_threshold=threshold,
    )
    cap = open_video_source(source)
    window_name = "Face Recognition (Press Q or ESC to quit)"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            boxes = detector.detect(frame)
            labels = [recognizer.predict_box(frame, box).format_label() for box in boxes]
            annotated = draw_detections(frame, boxes, labels=labels)

            if show_window:
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if cap.isOpened():
            cap.release()
        if show_window:
            cv2.destroyAllWindows()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Face collection, LBPH training, and recognition.")
    parser.add_argument("--collect", metavar="NAME", help="Collect face samples for NAME.")
    parser.add_argument("--samples", type=int, default=40, help="Samples to collect (default: 40).")
    parser.add_argument("--train", action="store_true", help="Train LBPH model from dataset/.")
    parser.add_argument("--recognize", action="store_true", help="Run live face recognition.")
    parser.add_argument("--source", default="0", help="Camera index or video path (default: 0).")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help=f"LBPH distance threshold (default: {DEFAULT_CONFIDENCE_THRESHOLD}).",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--no-display", action="store_true", help="Run without GUI windows.")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.collect:
        out_dir = collect_face_samples(
            person_name=args.collect,
            dataset_dir=args.dataset,
            num_samples=args.samples,
            source=args.source,
            show_window=not args.no_display,
        )
        print(f"Saved samples to: {out_dir}")
        return

    if args.train:
        label_map = train_lbph_model(
            dataset_dir=args.dataset,
            model_path=args.model,
            labels_path=args.labels,
        )
        print(f"Training complete. Labels saved: {label_map}")
        return

    run_recognition_demo(
        source=args.source,
        model_path=args.model,
        labels_path=args.labels,
        threshold=args.threshold,
        show_window=not args.no_display,
    )


if __name__ == "__main__":
    main()
