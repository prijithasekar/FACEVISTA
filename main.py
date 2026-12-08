"""Unified entry point for face detection, enrollment, LBPH training, and tracking."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2

from face_detection import FaceDetector, open_video_source, run_detection_demo
from face_recognition import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DATASET_DIR,
    DEFAULT_LABELS_PATH,
    DEFAULT_MODEL_PATH,
    IMAGE_EXTENSIONS,
    FaceRecognizer,
    collect_face_samples,
    train_lbph_model,
)
from face_tracking import FaceTrackerManager, draw_tracked_faces, run_tracking_demo


def load_optional_recognizer(
    model_path: Path = DEFAULT_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Optional[FaceRecognizer]:
    """Load FaceRecognizer if trained model files exist; otherwise return None."""
    if not Path(model_path).exists() or not Path(labels_path).exists():
        return None
    return FaceRecognizer(
        model_path=model_path,
        labels_path=labels_path,
        confidence_threshold=threshold,
    )


def run_pipeline(
    source: str | int = 0,
    tracker_type: str = "KCF",
    detect_interval: int = 5,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    model_path: Path = DEFAULT_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
    output_path: Optional[Path] = None,
    show_window: bool = True,
) -> dict[str, object]:
    """Run the integrated face detection, tracking, and recognition pipeline."""
    detector = FaceDetector()
    tracker_manager = FaceTrackerManager(
        tracker_type=tracker_type,
        detect_interval=detect_interval,
    )
    recognizer = load_optional_recognizer(
        model_path=model_path,
        labels_path=labels_path,
        threshold=threshold,
    )
    if recognizer is None:
        print("Notice: No trained model found in trainer/. Running detection + tracking only.")

    cap = open_video_source(source)
    writer: Optional[cv2.VideoWriter] = None
    window_name = "Face Detection, Tracking & Recognition (Press Q/ESC to quit)"

    frames_processed = 0
    seen_track_ids: set[int] = set()
    recognized_names: set[str] = set()
    prev_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            frames_processed += 1
            tracked_faces = tracker_manager.update(frame, detector, recognizer=recognizer)

            for track in tracked_faces:
                seen_track_ids.add(track.track_id)
                if track.recognition is not None and track.recognition.is_match:
                    recognized_names.add(track.recognition.name)

            now = time.perf_counter()
            elapsed = now - prev_time
            if elapsed > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / elapsed) if fps > 0 else (1.0 / elapsed)
            prev_time = now

            annotated = draw_tracked_faces(frame, tracked_faces)
            mode_text = "Recognition ON" if recognizer is not None else "Tracking Only (Untrained)"
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | Faces: {len(tracked_faces)} | {mode_text}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if output_path is not None:
                if writer is None:
                    out_file = Path(output_path)
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    height, width = annotated.shape[:2]
                    src_fps = cap.get(cv2.CAP_PROP_FPS)
                    write_fps = src_fps if src_fps and src_fps > 1.0 else 20.0
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_file), fourcc, write_fps, (width, height))
                writer.write(annotated)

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
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    return {
        "frames_processed": frames_processed,
        "unique_track_ids": sorted(seen_track_ids),
        "recognized_names": sorted(recognized_names),
    }


def _interactive_menu() -> None:
    """Prompt the user for an action when main.py is launched without arguments."""
    actions = {
        "1": "Collect face samples for a person",
        "2": "Train LBPH face recognizer",
        "3": "Run live detection + tracking + recognition",
        "4": "Run live face detection only",
        "5": "Run live face tracking only",
        "0": "Exit",
    }
    while True:
        print("\n=== ML Face Project ===")
        for key, label in actions.items():
            print(f"  {key}. {label}")
        choice = input("Select an option: ").strip()

        if choice == "1":
            name = input("Enter person name: ").strip()
            samples_raw = input("Number of samples [40]: ").strip()
            samples = int(samples_raw) if samples_raw else 40
            out_dir = collect_face_samples(person_name=name, num_samples=samples)
            total_images = len(
                [p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            )
            print(f"Samples saved to: {out_dir} ({total_images} image(s) total)")
        elif choice == "2":
            label_map = train_lbph_model()
            print(f"Training complete. Labels: {label_map}")
        elif choice == "3":
            summary = run_pipeline()
            print(f"Session finished: {summary}")
        elif choice == "4":
            run_detection_demo()
        elif choice == "5":
            run_tracking_demo()
        elif choice == "0":
            break
        else:
            print("Invalid selection. Please try again.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ML Face Project: Detection, Tracking, and LBPH Recognition."
    )
    subparsers = parser.add_subparsers(dest="command")

    detect_p = subparsers.add_parser("detect", help="Run face detection.")
    detect_p.add_argument("--source", default="0", help="Camera index or video path.")
    detect_p.add_argument("--no-display", action="store_true")

    collect_p = subparsers.add_parser("collect", help="Collect face samples into dataset/.")
    collect_p.add_argument("--name", required=True, help="Person name for enrollment.")
    collect_p.add_argument("--samples", type=int, default=40, help="Number of samples.")
    collect_p.add_argument("--source", default="0", help="Camera index or video path.")
    collect_p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    collect_p.add_argument("--no-display", action="store_true")

    train_p = subparsers.add_parser("train", help="Train LBPH model from dataset/.")
    train_p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    train_p.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    train_p.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)

    track_p = subparsers.add_parser("track", help="Run multi-face tracking.")
    track_p.add_argument("--source", default="0", help="Camera index or video path.")
    track_p.add_argument(
        "--tracker",
        default="KCF",
        choices=["KCF", "CSRT", "MIL", "CENTROID"],
    )
    track_p.add_argument("--detect-interval", type=int, default=5)
    track_p.add_argument("--no-display", action="store_true")

    run_p = subparsers.add_parser(
        "run",
        help="Run full detection + tracking + recognition pipeline.",
    )
    run_p.add_argument("--source", default="0", help="Camera index or video path.")
    run_p.add_argument(
        "--tracker",
        default="KCF",
        choices=["KCF", "CSRT", "MIL", "CENTROID"],
    )
    run_p.add_argument("--detect-interval", type=int, default=5)
    run_p.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    run_p.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    run_p.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    run_p.add_argument("--output", type=Path, default=None, help="Optional output video path.")
    run_p.add_argument("--no-display", action="store_true")

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    arg_list = sys.argv[1:] if argv is None else argv
    if not arg_list:
        _interactive_menu()
        return

    args = _build_parser().parse_args(arg_list)
    if args.command == "detect":
        run_detection_demo(source=args.source, show_window=not args.no_display)
    elif args.command == "collect":
        out_dir = collect_face_samples(
            person_name=args.name,
            dataset_dir=args.dataset,
            num_samples=args.samples,
            source=args.source,
            show_window=not args.no_display,
        )
        total_images = len(
            [p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        print(f"Samples saved to: {out_dir} ({total_images} image(s) total)")
    elif args.command == "train":
        label_map = train_lbph_model(
            dataset_dir=args.dataset,
            model_path=args.model,
            labels_path=args.labels,
        )
        print(f"Training complete. Labels: {label_map}")
    elif args.command == "track":
        run_tracking_demo(
            source=args.source,
            tracker_type=args.tracker,
            detect_interval=args.detect_interval,
            show_window=not args.no_display,
        )
    elif args.command == "run":
        summary = run_pipeline(
            source=args.source,
            tracker_type=args.tracker,
            detect_interval=args.detect_interval,
            threshold=args.threshold,
            model_path=args.model,
            labels_path=args.labels,
            output_path=args.output,
            show_window=not args.no_display,
        )
        print(f"Pipeline complete: {summary}")


if __name__ == "__main__":
    main()
