"""Face detection module using OpenCV Haar Cascade classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np

BoundingBox = Tuple[int, int, int, int]


class FaceDetector:
    """Detects frontal faces in BGR images using an OpenCV Haar Cascade."""

    def __init__(
        self,
        cascade_path: str | Path | None = None,
        scale_factor: float = 1.18,
        min_neighbors: int = 7,
        min_size: Tuple[int, int] = (60, 60),
        detection_width: int = 320,
        nms_iou_threshold: float = 0.35,
    ) -> None:
        resolved_path = (
            Path(cascade_path)
            if cascade_path is not None
            else Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        if not resolved_path.exists():
            raise FileNotFoundError(f"Haar cascade file not found: {resolved_path}")

        self.classifier = cv2.CascadeClassifier(str(resolved_path))
        if self.classifier.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {resolved_path}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.detection_width = detection_width
        self.nms_iou_threshold = nms_iou_threshold

    @staticmethod
    def to_grayscale(frame: np.ndarray) -> np.ndarray:
        """Convert a BGR frame to an equalized grayscale image for detection."""
        if frame.ndim == 2:
            gray = frame
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(gray)

    def detect(self, frame: np.ndarray) -> list[BoundingBox]:
        """Return deduplicated face bounding boxes as (x, y, w, h) tuples."""
        if frame is None or frame.size == 0:
            return []

        frame_h, frame_w = frame.shape[:2]
        scale = 1.0
        detect_input = frame
        if self.detection_width > 0 and frame_w > self.detection_width:
            scale = self.detection_width / float(frame_w)
            resized_h = max(1, int(round(frame_h * scale)))
            detect_input = cv2.resize(
                frame,
                (self.detection_width, resized_h),
                interpolation=cv2.INTER_AREA,
            )

        scaled_min_size = (
            max(24, int(round(self.min_size[0] * scale))),
            max(24, int(round(self.min_size[1] * scale))),
        )

        gray = self.to_grayscale(detect_input)
        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=scaled_min_size,
        )
        if len(faces) == 0:
            return []

        inv_scale = 1.0 / scale
        raw_boxes = [
            (
                int(round(x * inv_scale)),
                int(round(y * inv_scale)),
                int(round(w * inv_scale)),
                int(round(h * inv_scale)),
            )
            for (x, y, w, h) in faces
        ]
        return filter_duplicate_boxes(
            raw_boxes,
            frame_shape=frame.shape,
            iou_threshold=self.nms_iou_threshold,
        )


def _box_iou_and_containment(
    box_a: BoundingBox,
    box_b: BoundingBox,
) -> tuple[float, float]:
    """Return (IoU, intersection_over_smaller_box) for two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0, 0.0

    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter_area
    smaller = min(area_a, area_b)
    iou = inter_area / union if union > 0 else 0.0
    containment = inter_area / smaller if smaller > 0 else 0.0
    return iou, containment


def _is_chin_or_neck_false_positive(
    larger_box: BoundingBox,
    candidate_box: BoundingBox,
) -> bool:
    """Detect small false-positive sub-boxes sitting directly under a face's chin."""
    lx, ly, lw, lh = larger_box
    cx, cy, cw, ch = candidate_box
    if cw * ch >= 0.65 * (lw * lh):
        return False

    larger_center_x = lx + lw / 2.0
    cand_center_x = cx + cw / 2.0
    horizontally_aligned = abs(cand_center_x - larger_center_x) <= 0.40 * lw
    vertically_below_face = (ly + 0.45 * lh) <= cy <= (ly + 1.15 * lh)
    return horizontally_aligned and vertically_below_face


def filter_duplicate_boxes(
    boxes: Iterable[BoundingBox],
    frame_shape: Tuple[int, ...] | None = None,
    iou_threshold: float = 0.35,
    containment_threshold: float = 0.60,
    aspect_ratio_range: Tuple[float, float] = (0.65, 1.50),
) -> list[BoundingBox]:
    """Filter aspect-ratio outliers, duplicate overlaps, sub-boxes, and chin false positives."""
    valid: list[BoundingBox] = []
    min_aspect, max_aspect = aspect_ratio_range

    for raw_x, raw_y, raw_w, raw_h in boxes:
        x, y, w, h = int(raw_x), int(raw_y), int(raw_w), int(raw_h)
        if frame_shape is not None:
            fh, fw = frame_shape[:2]
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(fw, x + w)
            y2 = min(fh, y + h)
            x, y, w, h = x1, y1, x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        aspect = w / float(h)
        if not (min_aspect <= aspect <= max_aspect):
            continue
        valid.append((x, y, w, h))

    # Keep larger face boxes first so sub-boxes (mouth/chin) are suppressed by the full face.
    valid.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept: list[BoundingBox] = []

    for candidate in valid:
        duplicate = False
        for existing in kept:
            iou, containment = _box_iou_and_containment(existing, candidate)
            if iou >= iou_threshold or containment >= containment_threshold:
                duplicate = True
                break
            if _is_chin_or_neck_false_positive(existing, candidate):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return kept


def extract_face_roi(
    frame: np.ndarray,
    box: BoundingBox,
    target_size: Tuple[int, int] = (200, 200),
) -> np.ndarray:
    """Crop, convert to grayscale, and resize a face region for recognition."""
    x, y, w, h = box
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + w)
    y2 = min(frame_h, y + h)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bounding box {box} for frame shape {frame.shape}")

    roi = frame[y1:y2, x1:x2]
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return cv2.resize(gray_roi, target_size, interpolation=cv2.INTER_AREA)


def draw_detections(
    frame: np.ndarray,
    boxes: Iterable[BoundingBox],
    labels: Iterable[str] | None = None,
    color: Tuple[int, int, int] = (0, 220, 0),
) -> np.ndarray:
    """Draw bounding boxes and optional labels onto a copy of the frame."""
    annotated = frame.copy()
    label_list = list(labels) if labels is not None else []

    for idx, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        if idx < len(label_list) and label_list[idx]:
            text = label_list[idx]
            text_y = max(20, y - 10)
            cv2.putText(
                annotated,
                text,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )
    return annotated


def _try_open_webcam(index: int, backend: int) -> tuple[cv2.VideoCapture | None, str]:
    """Attempt once to open a webcam with the given backend and verify a frame."""
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None, "device failed to open (may be in use by another process or tab)"

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    ok, frame = cap.read()
    if not ok or frame is None or frame.size == 0:
        cap.release()
        return None, "device opened but failed to capture an initial frame"

    return cap, ""


def release_video_source(cap: cv2.VideoCapture | None) -> None:
    """Safely release an open VideoCapture instance."""
    if cap is not None:
        try:
            if cap.isOpened():
                cap.release()
        except Exception:
            pass


def open_video_source(source: str | int | Path) -> cv2.VideoCapture:
    """Open a webcam (preferring DirectShow on Windows) or a video file path."""
    if isinstance(source, Path):
        parsed: str | int = str(source)
    elif isinstance(source, str) and source.isdigit():
        parsed = int(source)
    else:
        parsed = source

    is_webcam = isinstance(parsed, int)
    if not is_webcam:
        cap = cv2.VideoCapture(str(parsed))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video source '{source}'.")
        return cap

    if parsed < 0:
        raise ValueError(f"Webcam index must be non-negative, got: {parsed}")

    backends = [
        ("cv2.CAP_DSHOW", cv2.CAP_DSHOW),
        ("cv2.CAP_MSMF", cv2.CAP_MSMF),
    ]
    errors: list[str] = []
    for backend_name, backend_flag in backends:
        cap, reason = _try_open_webcam(parsed, backend_flag)
        if cap is not None:
            return cap
        errors.append(f"{backend_name}: {reason}")

    raise RuntimeError(
        f"Unable to open camera {parsed} ({'; '.join(errors)}). "
        "Close any other Streamlit tab, Python process, or camera app using the webcam."
    )


def run_detection_demo(source: str | int = 0, show_window: bool = True) -> None:
    """Run real-time face detection on a webcam or video file."""
    detector = FaceDetector()
    cap = open_video_source(source)
    window_name = "Face Detection (Press Q or ESC to quit)"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                print("Warning: Failed to capture frame or end of video stream reached.")
                break

            boxes = detector.detect(frame)
            annotated = draw_detections(
                frame,
                boxes,
                labels=[f"Face {i + 1}" for i in range(len(boxes))],
            )
            cv2.putText(
                annotated,
                f"Faces: {len(boxes)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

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
    parser = argparse.ArgumentParser(description="Real-time Haar Cascade face detection.")
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (default: 0) or path to a video file.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to a single image to detect faces on.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output image path when using --image.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening a GUI window.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        detector = FaceDetector()
        boxes = detector.detect(frame)
        print(f"Detected {len(boxes)} face(s): {boxes}")
        annotated = draw_detections(
            frame,
            boxes,
            labels=[f"Face {i + 1}" for i in range(len(boxes))],
        )
        if args.output is not None:
            cv2.imwrite(str(args.output), annotated)
        if not args.no_display:
            cv2.imshow("Face Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    run_detection_demo(source=args.source, show_window=not args.no_display)


if __name__ == "__main__":
    main()
