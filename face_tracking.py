"""Multi-face tracking module combining OpenCV trackers with periodic re-detection."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from face_detection import BoundingBox, FaceDetector, open_video_source
from face_recognition import FaceRecognizer, RecognitionResult

_TRACKER_FACTORIES: Dict[str, Callable[[], cv2.Tracker]] = {
    "KCF": cv2.TrackerKCF_create,
    "CSRT": cv2.TrackerCSRT_create,
    "MIL": cv2.TrackerMIL_create,
}


@dataclass
class TrackedFace:
    """State of a tracked face across video frames."""

    track_id: int
    box: BoundingBox
    recognition: Optional[RecognitionResult] = None
    frames_missing: int = 0
    _tracker: Optional[cv2.Tracker] = None
    _recent_recognitions: List[RecognitionResult] = field(default_factory=list)

    def display_label(self) -> str:
        """Build a display label containing track ID and optional identity."""
        if self.recognition is None:
            return f"ID {self.track_id}"
        return f"ID {self.track_id} | {self.recognition.format_label()}"


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two (x, y, w, h) bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    union_area = aw * ah + bw * bh - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def centroid_distance(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Euclidean distance between centers of two (x, y, w, h) boxes."""
    cx_a = box_a[0] + box_a[2] / 2.0
    cy_a = box_a[1] + box_a[3] / 2.0
    cx_b = box_b[0] + box_b[2] / 2.0
    cy_b = box_b[1] + box_b[3] / 2.0
    return math.hypot(cx_a - cx_b, cy_a - cy_b)


def clamp_box(box: Iterable[float], frame_shape: Tuple[int, ...]) -> Optional[BoundingBox]:
    """Clamp a bounding box to frame boundaries; return None if degenerate."""
    frame_h, frame_w = frame_shape[:2]
    x, y, w, h = (int(round(v)) for v in box)
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + w)
    y2 = min(frame_h, y + h)
    clamped_w = x2 - x1
    clamped_h = y2 - y1
    if clamped_w < 10 or clamped_h < 10:
        return None
    return (x1, y1, clamped_w, clamped_h)


def _center_inside_box(inner: BoundingBox, outer: BoundingBox) -> bool:
    """Return True if the center point of inner lies inside outer."""
    cx = inner[0] + inner[2] / 2.0
    cy = inner[1] + inner[3] / 2.0
    ox, oy, ow, oh = outer
    return ox <= cx <= (ox + ow) and oy <= cy <= (oy + oh)


def _areas_compatible(box_a: BoundingBox, box_b: BoundingBox) -> bool:
    """Ensure two boxes have comparable sizes before centroid-only matching."""
    area_a = max(1, box_a[2] * box_a[3])
    area_b = max(1, box_b[2] * box_b[3])
    ratio = area_a / float(area_b)
    return 0.35 <= ratio <= 2.8


class FaceTrackerManager:
    """Tracks multiple faces across frames using visual tracking + periodic detection."""

    def __init__(
        self,
        tracker_type: str = "KCF",
        detect_interval: int = 5,
        max_missing_frames: int = 4,
        iou_threshold: float = 0.20,
        max_centroid_distance: float = 90.0,
    ) -> None:
        normalized_type = tracker_type.upper()
        if normalized_type != "CENTROID" and normalized_type not in _TRACKER_FACTORIES:
            supported = ", ".join([*_TRACKER_FACTORIES.keys(), "CENTROID"])
            raise ValueError(f"Unsupported tracker_type '{tracker_type}'. Choose from: {supported}")
        if detect_interval < 1:
            raise ValueError("detect_interval must be >= 1.")

        self.tracker_type = normalized_type
        self.detect_interval = detect_interval
        self.max_missing_frames = max_missing_frames
        self.iou_threshold = iou_threshold
        self.max_centroid_distance = max_centroid_distance

        self._next_id = 1
        self._frame_count = 0
        self._tracks: Dict[int, TrackedFace] = {}

    def _create_cv_tracker(self, frame: np.ndarray, box: BoundingBox) -> Optional[cv2.Tracker]:
        if self.tracker_type == "CENTROID":
            return None
        tracker = _TRACKER_FACTORIES[self.tracker_type]()
        tracker.init(frame, box)
        return tracker

    def _update_visual_trackers(self, frame: np.ndarray) -> None:
        for track_id, track in list(self._tracks.items()):
            if track._tracker is None:
                continue
            ok, raw_box = track._tracker.update(frame)
            clamped = clamp_box(raw_box, frame.shape) if ok else None
            if clamped is not None:
                track.box = clamped
                track.frames_missing = 0
            else:
                track.frames_missing += 1
                track._tracker = None
                if track.frames_missing > self.max_missing_frames:
                    del self._tracks[track_id]

    def _match_detections(
        self, detections: list[BoundingBox]
    ) -> tuple[Dict[int, BoundingBox], list[BoundingBox]]:
        """Match detected boxes to existing tracks using IoU and relative centroid proximity."""
        if not self._tracks or not detections:
            return {}, list(detections)

        candidate_pairs: list[tuple[float, float, int, int]] = []
        for track_id, track in self._tracks.items():
            for det_idx, det_box in enumerate(detections):
                iou = compute_iou(track.box, det_box)
                dist = centroid_distance(track.box, det_box)
                allowed_dist = max(
                    self.max_centroid_distance,
                    0.75 * max(track.box[2], track.box[3], det_box[2], det_box[3]),
                )
                centroid_ok = dist <= allowed_dist and _areas_compatible(track.box, det_box)
                if iou >= self.iou_threshold or centroid_ok:
                    candidate_pairs.append((iou, -dist, track_id, det_idx))

        candidate_pairs.sort(reverse=True)
        matched_tracks: Dict[int, BoundingBox] = {}
        matched_det_indices: set[int] = set()

        for _, _, track_id, det_idx in candidate_pairs:
            if track_id in matched_tracks or det_idx in matched_det_indices:
                continue
            matched_tracks[track_id] = detections[det_idx]
            matched_det_indices.add(det_idx)

        unmatched = [
            det_box for idx, det_box in enumerate(detections) if idx not in matched_det_indices
        ]
        return matched_tracks, unmatched

    def _overlaps_existing_track(self, box: BoundingBox) -> bool:
        """Prevent spawning a duplicate track ID on top of an active tracked face."""
        for track in self._tracks.values():
            if compute_iou(track.box, box) >= 0.30:
                return True
            if _center_inside_box(box, track.box) or _center_inside_box(track.box, box):
                return True
        return False

    def _deduplicate_tracks(self) -> None:
        """Remove newer duplicate tracks that converge onto the same face."""
        ordered_ids = sorted(self._tracks.keys())
        removed: set[int] = set()
        for idx, tid_a in enumerate(ordered_ids):
            if tid_a in removed or tid_a not in self._tracks:
                continue
            track_a = self._tracks[tid_a]
            for tid_b in ordered_ids[idx + 1 :]:
                if tid_b in removed or tid_b not in self._tracks:
                    continue
                track_b = self._tracks[tid_b]
                if compute_iou(track_a.box, track_b.box) >= 0.45:
                    removed.add(tid_b)
        for tid in removed:
            del self._tracks[tid]

    @staticmethod
    def _smooth_recognition(
        track: TrackedFace,
        raw_result: RecognitionResult,
        threshold: float,
    ) -> RecognitionResult:
        """Confirm borderline LBPH matches only when repeated; drop Unknown immediately."""
        track._recent_recognitions.append(raw_result)
        if len(track._recent_recognitions) > 3:
            track._recent_recognitions.pop(0)

        if not raw_result.is_match:
            return raw_result

        if raw_result.confidence <= threshold * 0.80:
            return raw_result

        matching_hits = [
            item
            for item in track._recent_recognitions
            if item.is_match and item.name == raw_result.name
        ]
        if len(matching_hits) >= 2:
            mean_conf = sum(item.confidence for item in matching_hits) / len(matching_hits)
            if mean_conf <= threshold * 0.92:
                return raw_result

        return RecognitionResult(
            label_id=None,
            name="Unknown",
            confidence=raw_result.confidence,
            is_match=False,
        )

    def _resolve_duplicate_identities(self, threshold: float) -> None:
        """Ensure the same registered identity is never assigned to two faces in one frame."""
        by_name: Dict[str, List[TrackedFace]] = {}
        for track in self._tracks.values():
            if track.frames_missing != 0 or track.recognition is None:
                continue
            if track.recognition.is_match:
                by_name.setdefault(track.recognition.name, []).append(track)

        for tracks in by_name.values():
            if len(tracks) < 2:
                continue
            tracks.sort(key=lambda t: t.recognition.confidence if t.recognition else 999.0)
            best_conf = tracks[0].recognition.confidence if tracks[0].recognition else 999.0
            second_conf = tracks[1].recognition.confidence if tracks[1].recognition else 999.0
            ambiguous = (second_conf - best_conf) < 5.0 and best_conf > (threshold * 0.75)

            start_demote_idx = 0 if ambiguous else 1
            for track in tracks[start_demote_idx:]:
                conf = track.recognition.confidence if track.recognition else 999.0
                track.recognition = RecognitionResult(
                    label_id=None,
                    name="Unknown",
                    confidence=conf,
                    is_match=False,
                )

    def _register_track(
        self,
        frame: np.ndarray,
        box: BoundingBox,
        recognizer: Optional[FaceRecognizer],
    ) -> None:
        if self._overlaps_existing_track(box):
            return

        track_id = self._next_id
        self._next_id += 1
        tracker = self._create_cv_tracker(frame, box)
        track = TrackedFace(
            track_id=track_id,
            box=box,
            recognition=None,
            frames_missing=0,
            _tracker=tracker,
        )
        if recognizer is not None:
            raw_rec = recognizer.predict_box(frame, box)
            track.recognition = self._smooth_recognition(
                track, raw_rec, recognizer.confidence_threshold
            )
        self._tracks[track_id] = track

    def update(
        self,
        frame: np.ndarray,
        detector: FaceDetector,
        recognizer: Optional[FaceRecognizer] = None,
    ) -> list[TrackedFace]:
        """Advance tracking by one frame and return currently active TrackedFace items."""
        if frame is None or frame.size == 0:
            return []

        should_detect = (
            self._frame_count % self.detect_interval == 0
            or not self._tracks
            or self.tracker_type == "CENTROID"
        )
        self._frame_count += 1

        if not should_detect:
            self._update_visual_trackers(frame)
            return [t for t in self._tracks.values() if t.frames_missing == 0]

        detections = [
            clamped
            for det in detector.detect(frame)
            if (clamped := clamp_box(det, frame.shape)) is not None
        ]
        matched_tracks, unmatched_detections = self._match_detections(detections)

        for track_id, track in list(self._tracks.items()):
            if track_id in matched_tracks:
                box = matched_tracks[track_id]
                track.box = box
                track.frames_missing = 0
                track._tracker = self._create_cv_tracker(frame, box)
                if recognizer is not None:
                    raw_rec = recognizer.predict_box(frame, box)
                    track.recognition = self._smooth_recognition(
                        track, raw_rec, recognizer.confidence_threshold
                    )
            else:
                track.frames_missing += 1
                track._tracker = None
                if track.frames_missing > self.max_missing_frames:
                    del self._tracks[track_id]

        for det_box in unmatched_detections:
            self._register_track(frame, det_box, recognizer)

        self._deduplicate_tracks()
        if recognizer is not None:
            self._resolve_duplicate_identities(recognizer.confidence_threshold)
        return [t for t in self._tracks.values() if t.frames_missing == 0]


def _rects_overlap(
    rect_a: Tuple[int, int, int, int],
    rect_b: Tuple[int, int, int, int],
) -> bool:
    ax1, ay1, aw, ah = rect_a
    bx1, by1, bw, bh = rect_b
    return not (
        ax1 + aw <= bx1
        or bx1 + bw <= ax1
        or ay1 + ah <= by1
        or by1 + bh <= ay1
    )


def _find_label_rect(
    box: BoundingBox,
    text_w: int,
    text_h: int,
    frame_shape: Tuple[int, ...],
    placed_rects: List[Tuple[int, int, int, int]],
) -> Tuple[int, int, int, int]:
    """Choose a non-overlapping label rectangle near the bounding box."""
    frame_h, frame_w = frame_shape[:2]
    pad_x, pad_y = 6, 5
    pill_w = min(frame_w, text_w + 2 * pad_x)
    pill_h = text_h + 2 * pad_y

    x, y, _, h = box
    clamped_x = max(0, min(x, max(0, frame_w - pill_w)))
    candidates_y = [
        y - pill_h - 4,
        y + h + 4,
        y + 4,
        y - 2 * pill_h - 8,
        y + h + pill_h + 8,
    ]
    for cand_y in candidates_y:
        cy = max(0, min(cand_y, max(0, frame_h - pill_h)))
        rect = (clamped_x, cy, pill_w, pill_h)
        if not any(_rects_overlap(rect, existing) for existing in placed_rects):
            return rect

    fallback_y = max(40, min(y + h + 4, max(0, frame_h - pill_h)))
    return (clamped_x, fallback_y, pill_w, pill_h)


def draw_tracked_faces(frame: np.ndarray, tracked_faces: Iterable[TrackedFace]) -> np.ndarray:
    """Draw tracked bounding boxes, track IDs, and non-overlapping recognition labels."""
    annotated = frame.copy()
    frame_h, frame_w = annotated.shape[:2]
    # Reserve the top status banner region so face labels do not overlap the FPS bar.
    placed_rects: List[Tuple[int, int, int, int]] = [(0, 0, frame_w, 40)]

    for track in tracked_faces:
        x, y, w, h = track.box
        if track.recognition is None or track.recognition.is_match:
            color = (0, 210, 0)
        else:
            color = (0, 140, 255)

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        label = track.display_label()
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        pill_x, pill_y, pill_w, pill_h = _find_label_rect(
            track.box, text_w, text_h + baseline, annotated.shape, placed_rects
        )
        placed_rects.append((pill_x, pill_y, pill_w, pill_h))

        cv2.rectangle(
            annotated,
            (pill_x, pill_y),
            (pill_x + pill_w, pill_y + pill_h),
            color,
            -1,
        )
        text_org = (pill_x + 6, pill_y + pill_h - baseline - 4)
        cv2.putText(
            annotated,
            label,
            text_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
    return annotated


def run_tracking_demo(
    source: str | int = 0,
    tracker_type: str = "KCF",
    detect_interval: int = 5,
    show_window: bool = True,
) -> None:
    """Run real-time face detection and tracking on a video source."""
    detector = FaceDetector()
    tracker_manager = FaceTrackerManager(
        tracker_type=tracker_type,
        detect_interval=detect_interval,
    )
    cap = open_video_source(source)
    window_name = f"Face Tracking ({tracker_type}) - Press Q or ESC to quit"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            tracked = tracker_manager.update(frame, detector)
            annotated = draw_tracked_faces(frame, tracked)
            cv2.putText(
                annotated,
                f"Active tracks: {len(tracked)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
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
    parser = argparse.ArgumentParser(description="Multi-face tracking demo.")
    parser.add_argument("--source", default="0", help="Camera index or video path (default: 0).")
    parser.add_argument(
        "--tracker",
        default="KCF",
        choices=["KCF", "CSRT", "MIL", "CENTROID"],
        help="Tracker backend (default: KCF).",
    )
    parser.add_argument(
        "--detect-interval",
        type=int,
        default=5,
        help="Re-run face detector every N frames (default: 5).",
    )
    parser.add_argument("--no-display", action="store_true", help="Run without GUI window.")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_tracking_demo(
        source=args.source,
        tracker_type=args.tracker,
        detect_interval=args.detect_interval,
        show_window=not args.no_display,
    )


if __name__ == "__main__":
    main()
