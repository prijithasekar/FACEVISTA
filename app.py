"""FACEVISTA Streamlit Web Dashboard.

Provides a local-only web interface for real-time face detection, tracking,
LBPH face recognition, user enrollment/consent management, and SQLite
attendance logging while reusing the existing CLI modules.
"""

from __future__ import annotations

import csv
import io
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

import cv2
import streamlit as st

from attendance_db import AttendanceStore
from dashboard_helpers import (
    get_model_status,
    get_registered_users,
    load_dashboard_recognizer,
    process_detection_frame,
    process_tracked_frame,
)
from face_detection import (
    FaceDetector,
    draw_detections,
    extract_face_roi,
    open_video_source,
    release_video_source,
)
from face_recognition import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DATASET_DIR,
    FACE_ROI_SIZE,
    IMAGE_EXTENSIONS,
    _collection_instruction,
    sanitize_person_name,
    train_lbph_model,
)
from face_tracking import FaceTrackerManager

PAGES = [
    "Home Dashboard",
    "Live Face Detection",
    "Face Recognition",
    "Face Tracking",
    "Registered Users",
    "Attendance History",
]

CUSTOM_CSS = """
<style>
    .fv-header {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        color: #f8fafc;
        margin-bottom: 1rem;
    }
    .fv-header h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .fv-header p {
        margin: 0.25rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.92rem;
    }
    .fv-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #0f766e;
        color: #f0fdfa;
        margin-top: 0.5rem;
    }
    .fv-card {
        padding: 0.95rem 1.1rem;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(15, 23, 42, 0.03);
        margin-bottom: 0.75rem;
    }
</style>
"""


_CAMERA_LOCK = threading.Lock()
_ACTIVE_CAMERAS: Dict[int, tuple[str, cv2.VideoCapture]] = {}


def _init_session_state() -> None:
    defaults = {
        "session_id": uuid.uuid4().hex,
        "camera_running": False,
        "camera_status": "STOPPED",
        "active_cap": None,
        "active_camera_index": None,
        "enroll_running": False,
        "last_page": PAGES[0],
        "camera_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _release_session_camera() -> None:
    """Release any VideoCapture owned by this Streamlit session."""
    session_id = st.session_state.get("session_id")
    with _CAMERA_LOCK:
        session_cap = st.session_state.get("active_cap")
        if session_cap is not None:
            release_video_source(session_cap)
            st.session_state["active_cap"] = None
            st.session_state["active_camera_index"] = None

        for cam_idx, (owner_id, registered_cap) in list(_ACTIVE_CAMERAS.items()):
            if owner_id == session_id:
                if registered_cap is not session_cap:
                    release_video_source(registered_cap)
                del _ACTIVE_CAMERAS[cam_idx]


def _acquire_session_camera(camera_index: int) -> cv2.VideoCapture:
    """Acquire a single validated VideoCapture for this session without duplicates."""
    session_id = st.session_state["session_id"]
    with _CAMERA_LOCK:
        existing = st.session_state.get("active_cap")
        existing_idx = st.session_state.get("active_camera_index")
        if existing is not None and existing_idx == camera_index and existing.isOpened():
            return existing

        if existing is not None:
            release_video_source(existing)
            st.session_state["active_cap"] = None
            st.session_state["active_camera_index"] = None

        owner_entry = _ACTIVE_CAMERAS.get(camera_index)
        if owner_entry is not None:
            owner_id, owner_cap = owner_entry
            if owner_id != session_id and owner_cap.isOpened():
                raise RuntimeError(
                    f"Camera {camera_index} is already in use by another active dashboard session. "
                    "Stop the other stream before starting here."
                )
            release_video_source(owner_cap)
            del _ACTIVE_CAMERAS[camera_index]

        cap = open_video_source(camera_index)
        st.session_state["active_cap"] = cap
        st.session_state["active_camera_index"] = camera_index
        _ACTIVE_CAMERAS[camera_index] = (session_id, cap)
        return cap


def _get_attendance_store() -> AttendanceStore:
    store = AttendanceStore()
    users = get_registered_users()
    store.sync_registered_users([u["name"] for u in users])
    return store


def _format_camera_status(status: str) -> str:
    return f"Camera Status: **{status}** (Windows DirectShow `cv2.CAP_DSHOW`)"


def _render_camera_controls(mode_key: str):
    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        start_clicked = st.button(
            "Start Camera",
            key=f"start_{mode_key}",
            type="primary",
            width="stretch",
            disabled=st.session_state["camera_running"],
        )
    with col2:
        stop_clicked = st.button(
            "Stop Camera",
            key=f"stop_{mode_key}",
            type="secondary",
            width="stretch",
            disabled=not st.session_state["camera_running"],
        )
    with col3:
        status_placeholder = st.empty()
        status_placeholder.caption(_format_camera_status(st.session_state["camera_status"]))

    if start_clicked:
        st.session_state["camera_error"] = None
        st.session_state["camera_running"] = True
        st.session_state["camera_status"] = "CONNECTING"
        st.rerun()
    if stop_clicked:
        _release_session_camera()
        st.session_state["camera_running"] = False
        st.session_state["camera_status"] = "STOPPED"
        st.rerun()

    return status_placeholder


def _run_live_camera_loop(
    mode: str,
    camera_index: int,
    tracker_type: str,
    detect_interval: int,
    confidence_threshold: float,
    cooldown_seconds: int,
    status_placeholder=None,
    overlay_recognition_in_tracking: bool = True,
    attendance_store: Optional[AttendanceStore] = None,
) -> None:
    if st.session_state.get("camera_error"):
        st.error(st.session_state["camera_error"])

    if not st.session_state["camera_running"]:
        _release_session_camera()
        st.info("Click **Start Camera** to begin the local webcam stream.")
        return

    metrics_placeholder = st.empty()
    frame_placeholder = st.empty()
    details_placeholder = st.empty()

    cap: Optional[cv2.VideoCapture] = None
    try:
        detector = FaceDetector()
        tracker_manager = FaceTrackerManager(
            tracker_type=tracker_type,
            detect_interval=detect_interval,
        )
        recognizer = None
        if mode == "recognition" or (mode == "tracking" and overlay_recognition_in_tracking):
            recognizer = load_dashboard_recognizer(threshold=confidence_threshold)

        if mode == "recognition" and recognizer is None:
            st.warning(
                "No trained LBPH model found in `trainer/`. Showing Unknown faces until "
                "you train the model on the **Registered Users** page."
            )
        elif mode == "recognition" and recognizer is not None and recognizer.num_classes == 1:
            only_name = next(iter(recognizer.label_map.values()))
            st.info(
                f"Single-user LBPH model active (`{only_name}`). With 1 registered identity, "
                "LBPH rejects strangers solely using the distance threshold slider. Lower the "
                "threshold if strangers match, or enroll additional users for stronger separation."
            )

        cap = _acquire_session_camera(camera_index)
        st.session_state["camera_status"] = "LIVE"
        if status_placeholder is not None:
            status_placeholder.caption(_format_camera_status("LIVE"))

        prev_time = time.perf_counter()
        last_ui_update = 0.0
        last_detections_snapshot: list[dict[str, object]] = []
        fps = 0.0

        while st.session_state.get("camera_running", False):
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                st.warning("Camera stream ended or failed to capture a frame.")
                st.session_state["camera_running"] = False
                st.session_state["camera_status"] = "STOPPED"
                if status_placeholder is not None:
                    status_placeholder.caption(_format_camera_status("STOPPED"))
                break

            now = time.perf_counter()
            elapsed = now - prev_time
            if elapsed > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / elapsed) if fps > 0 else (1.0 / elapsed)
            prev_time = now

            if mode == "detection":
                annotated, face_count = process_detection_frame(frame, detector, fps=fps)
                if (now - last_ui_update) >= 0.35:
                    last_ui_update = now
                    with metrics_placeholder.container():
                        m1, m2 = st.columns(2)
                        m1.metric("FPS", f"{fps:.1f}")
                        m2.metric("Faces Detected", face_count)
            else:
                annotated, telemetry = process_tracked_frame(
                    frame=frame,
                    detector=detector,
                    tracker_manager=tracker_manager,
                    recognizer=recognizer,
                    attendance_store=attendance_store if mode == "recognition" else None,
                    cooldown_seconds=cooldown_seconds,
                    fps=fps,
                    source_name="streamlit",
                )
                detections_changed = telemetry.detections != last_detections_snapshot
                if detections_changed or (now - last_ui_update) >= 0.35 or telemetry.newly_logged_names:
                    last_ui_update = now
                    last_detections_snapshot = list(telemetry.detections)
                    with metrics_placeholder.container():
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("FPS", f"{fps:.1f}")
                        m2.metric("Active Tracks", telemetry.faces_detected)
                        m3.metric("Recognized", len(telemetry.recognized_names))
                        m4.metric("Unknown Faces", telemetry.unknown_count)

                    with details_placeholder.container():
                        if telemetry.detections:
                            st.dataframe(telemetry.detections, width="stretch", hide_index=True)
                        else:
                            st.caption("No faces currently detected in frame.")

                        if telemetry.newly_logged_names:
                            st.success(
                                f"Attendance recorded locally for: {', '.join(telemetry.newly_logged_names)}"
                            )

            rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", width="stretch")

    except Exception as exc:
        st.session_state["camera_running"] = False
        st.session_state["camera_status"] = "ERROR"
        if status_placeholder is not None:
            status_placeholder.caption(_format_camera_status("ERROR"))
        st.session_state["camera_error"] = (
            f"Webcam initialization or capture failed (Camera {camera_index}): {exc}"
        )
        st.error(st.session_state["camera_error"])
    finally:
        _release_session_camera()


def _render_home_page(store: AttendanceStore) -> None:
    users = get_registered_users()
    model_status = get_model_status()
    summary = store.get_summary()
    consents = store.list_user_consents()
    total_samples = sum(u["sample_count"] for u in users)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Registered Users", len(users))
    k2.metric("Local Face Samples", total_samples)
    k3.metric("LBPH Model", "Trained" if model_status["trained"] else "Untrained")
    k4.metric("Check-ins Today", summary["today_logs"])

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Registered Dataset Overview")
        if users:
            rows = [
                {
                    "Person Name": u["name"],
                    "Samples": u["sample_count"],
                    "Attendance Consent": "Consented" if consents.get(u["name"], False) else "Not Consented",
                }
                for u in users
            ]
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.info("No registered users found in `dataset/`. Use **Registered Users** to enroll.")

        st.subheader("Recent Attendance Logs")
        recent = store.get_attendance_records(limit=10)
        if recent:
            st.dataframe(recent, width="stretch", hide_index=True)
        else:
            st.caption("No local attendance records logged yet.")

    with right:
        st.subheader("System & Privacy Status")
        st.markdown(
            f"""
            <div class="fv-card">
                <strong>Local Biometric Storage</strong><br/>
                Face samples are stored strictly in <code>dataset/</code> and LBPH weights in
                <code>trainer/</code>. No biometric images are uploaded or shared externally.
            </div>
            <div class="fv-card">
                <strong>Consent-Gated Attendance</strong><br/>
                SQLite database (<code>facevista.db</code>) logs attendance <em>only</em> for
                registered users who have opted in ({summary['consented_users']} consented).
            </div>
            <div class="fv-card">
                <strong>Trained Labels</strong><br/>
                {', '.join(model_status['labels']) if model_status['labels'] else 'None trained yet'}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_registered_users_page(store: AttendanceStore, camera_index: int) -> None:
    st.subheader("Registered Users & Biometric Consent")
    st.caption(
        "All biometric samples stay strictly on your local disk (`dataset/`). "
        "Enable attendance consent only for users who agree to local SQLite attendance logging."
    )

    users = get_registered_users()
    consents = store.list_user_consents()

    if users:
        for user in users:
            name = user["name"]
            with st.container(border=True):
                c1, c2, c3 = st.columns([1, 2.5, 1.5])
                with c1:
                    if user["sample_paths"]:
                        thumb = cv2.imread(str(user["sample_paths"][0]), cv2.IMREAD_GRAYSCALE)
                        if thumb is not None:
                            st.image(thumb, width=96, caption=name)
                with c2:
                    st.markdown(f"### {name}")
                    st.write(f"Local Samples: **{user['sample_count']}** (`dataset/{name}/`)")
                with c3:
                    current_consent = consents.get(name, False)
                    new_consent = st.toggle(
                        "Attendance Consent",
                        value=current_consent,
                        key=f"consent_{name}",
                    )
                    if new_consent != current_consent:
                        store.set_user_consent(name, new_consent)
                        st.toast(f"Updated consent for {name}: {'Granted' if new_consent else 'Revoked'}")
    else:
        st.info("No users enrolled in `dataset/` yet.")

    st.divider()
    col_train, col_enroll = st.columns(2)

    with col_train:
        st.subheader("Train LBPH Recognition Model")
        model_status = get_model_status()
        st.write(
            f"Current status: **{'Trained' if model_status['trained'] else 'Not Trained'}** "
            f"({len(model_status['labels'])} label(s))"
        )
        if st.button("Train / Retrain LBPH Model", type="primary", width="stretch"):
            try:
                with st.spinner("Training OpenCV LBPH model from local dataset/..."):
                    label_map = train_lbph_model()
                st.success(f"Training complete! Registered labels: {label_map}")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

    with col_enroll:
        st.subheader("Enroll New User via Webcam")
        with st.form("enroll_form"):
            enroll_name = st.text_input("Person Name", placeholder="e.g. Prijitha")
            num_samples = st.number_input("Samples to Capture", min_value=5, max_value=100, value=40)
            consent_on_enroll = st.checkbox("Grant attendance logging consent", value=False)
            start_enroll = st.form_submit_button("Start Enrollment Capture", width="stretch")

        if start_enroll:
            if not enroll_name.strip():
                st.error("Please enter a valid person name.")
            else:
                _run_streamlit_enrollment(
                    person_name=enroll_name,
                    num_samples=int(num_samples),
                    camera_index=camera_index,
                    store=store,
                    grant_consent=consent_on_enroll,
                )


def _run_streamlit_enrollment(
    person_name: str,
    num_samples: int,
    camera_index: int,
    store: AttendanceStore,
    grant_consent: bool,
) -> None:
    """Capture face samples directly inside Streamlit without modifying CLI behavior."""
    safe_name = sanitize_person_name(person_name)
    person_dir = DEFAULT_DATASET_DIR / safe_name
    person_dir.mkdir(parents=True, exist_ok=True)
    existing_count = len(
        [p for p in person_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    )

    progress_bar = st.progress(0.0, text=f"Preparing webcam for {safe_name}...")
    preview_box = st.empty()
    stop_enroll = st.button("Stop Enrollment Early", key="stop_enroll_btn")

    cap: Optional[cv2.VideoCapture] = None
    captured = 0
    last_capture_time = 0.0
    try:
        detector = FaceDetector()
        cap = _acquire_session_camera(camera_index)
        while captured < num_samples and not stop_enroll:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                st.warning("Camera stopped returning frames during enrollment.")
                break

            boxes = detector.detect(frame)
            display = frame.copy()
            now = time.monotonic()
            if boxes:
                largest_box = max(boxes, key=lambda b: b[2] * b[3])
                if (now - last_capture_time) >= 0.25:
                    roi = extract_face_roi(frame, largest_box, target_size=FACE_ROI_SIZE)
                    sample_idx = existing_count + captured + 1
                    sample_path = person_dir / f"{safe_name}_{sample_idx:04d}.jpg"
                    if cv2.imwrite(str(sample_path), roi):
                        captured += 1
                        last_capture_time = now
                display = draw_detections(
                    display,
                    [largest_box],
                    labels=[f"{safe_name} ({captured}/{num_samples})"],
                )

            tip = _collection_instruction(captured, num_samples)
            progress_bar.progress(
                min(1.0, captured / max(1, num_samples)),
                text=f"Captured {captured}/{num_samples} — {tip}",
            )
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            preview_box.image(rgb, channels="RGB", width="stretch")
            time.sleep(0.01)

        if captured > 0:
            store.sync_registered_users([safe_name])
            store.set_user_consent(safe_name, grant_consent)
            st.success(
                f"Saved {captured} face sample(s) locally to `dataset/{safe_name}/`. "
                "Click **Train / Retrain LBPH Model** to include this user in recognition."
            )
        else:
            st.warning("No face samples were captured. Ensure good lighting and face visibility.")
    except Exception as exc:
        st.error(f"Enrollment error: {exc}")
    finally:
        _release_session_camera()


def _render_attendance_history_page(store: AttendanceStore) -> None:
    st.subheader("Attendance History (Local SQLite)")
    st.caption(
        "Records are stored locally in `facevista.db` exclusively for consenting registered users."
    )

    users = [u["name"] for u in get_registered_users()]
    c1, c2, c3 = st.columns([2, 1.5, 1])
    with c1:
        selected_user = st.selectbox("Filter by User", options=["All", *users])
    with c2:
        use_date_filter = st.checkbox("Filter by Date", value=False)
        selected_date = st.date_input("Date") if use_date_filter else None
    with c3:
        row_limit = st.number_input("Max Rows", min_value=10, max_value=1000, value=200)

    date_str = selected_date.strftime("%Y-%m-%d") if selected_date is not None else None
    records = store.get_attendance_records(
        person_name=selected_user,
        date_filter=date_str,
        limit=int(row_limit),
    )

    summary = store.get_summary()
    m1, m2, m3 = st.columns(3)
    m1.metric("Matching Records", len(records))
    m2.metric("Total Stored Logs", summary["total_logs"])
    m3.metric("Unique Check-ins Today", summary["today_unique_users"])

    if records:
        st.dataframe(records, width="stretch", hide_index=True)

        csv_buf = io.StringIO()
        writer = csv.DictWriter(csv_buf, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
        st.download_button(
            label="Download Filtered Attendance CSV",
            data=csv_buf.getvalue(),
            file_name="facevista_attendance.csv",
            mime="text/csv",
        )
    else:
        st.info("No attendance records match the current filters.")


def main() -> None:
    st.set_page_config(
        page_title="FACEVISTA Dashboard",
        page_icon="🎥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    with st.sidebar:
        st.markdown("## FACEVISTA")
        st.caption("Local Biometric Vision & Attendance")
        page = st.radio("Navigation", PAGES, index=0)

        if st.session_state["last_page"] != page:
            _release_session_camera()
            st.session_state["camera_running"] = False
            st.session_state["camera_status"] = "STOPPED"
            st.session_state["camera_error"] = None
            st.session_state["last_page"] = page

        st.divider()
        st.markdown("### Camera & Model Settings")
        camera_index = int(st.number_input("Webcam Index", min_value=0, max_value=10, value=0))
        tracker_type = st.selectbox("Tracker Backend", ["KCF", "CSRT", "MIL", "CENTROID"], index=0)
        detect_interval = int(st.slider("Re-detect Interval (frames)", 1, 15, 5))
        confidence_threshold = float(
            st.slider(
                "LBPH Distance Threshold (lower = stricter)",
                30.0,
                85.0,
                DEFAULT_CONFIDENCE_THRESHOLD,
                1.0,
            )
        )
        cooldown_seconds = int(st.slider("Attendance Cooldown (sec)", 10, 300, 60, 10))

        st.divider()
        st.success("Privacy Mode: 100% Local\nImages & SQLite stay on-device.")

    st.markdown(
        f"""
        <div class="fv-header">
            <h1>FACEVISTA — {page}</h1>
            <p>Real-time Haar Cascade detection, multi-face tracking, and local LBPH recognition.</p>
            <span class="fv-badge">Local Only • DirectShow Webcam • Consent-Gated SQLite</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    store = _get_attendance_store()

    if page == "Home Dashboard":
        _render_home_page(store)
    elif page == "Live Face Detection":
        status_ph = _render_camera_controls("detection")
        _run_live_camera_loop(
            mode="detection",
            camera_index=camera_index,
            tracker_type=tracker_type,
            detect_interval=detect_interval,
            confidence_threshold=confidence_threshold,
            cooldown_seconds=cooldown_seconds,
            status_placeholder=status_ph,
        )
    elif page == "Face Recognition":
        status_ph = _render_camera_controls("recognition")
        _run_live_camera_loop(
            mode="recognition",
            camera_index=camera_index,
            tracker_type=tracker_type,
            detect_interval=detect_interval,
            confidence_threshold=confidence_threshold,
            cooldown_seconds=cooldown_seconds,
            status_placeholder=status_ph,
            attendance_store=store,
        )
    elif page == "Face Tracking":
        overlay_rec = st.checkbox(
            "Overlay Registered / Unknown Labels (when model is trained)",
            value=True,
            disabled=st.session_state["camera_running"],
        )
        status_ph = _render_camera_controls("tracking")
        _run_live_camera_loop(
            mode="tracking",
            camera_index=camera_index,
            tracker_type=tracker_type,
            detect_interval=detect_interval,
            confidence_threshold=confidence_threshold,
            cooldown_seconds=cooldown_seconds,
            status_placeholder=status_ph,
            overlay_recognition_in_tracking=overlay_rec,
        )
    elif page == "Registered Users":
        _render_registered_users_page(store, camera_index=camera_index)
    elif page == "Attendance History":
        _render_attendance_history_page(store)


if __name__ == "__main__":
    main()
