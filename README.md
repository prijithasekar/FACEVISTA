# FACEVISTA

Local-first real-time face detection, multi-face tracking, LBPH face recognition, and consent-gated SQLite attendance dashboard built with Python, OpenCV, and Streamlit.

## Features
- **Face Detection** (`face_detection.py`): Haar Cascade detection (`haarcascade_frontalface_default.xml`) with downscaled detection for speed, aspect-ratio filtering, overlap/NMS deduplication, and chin/neck false-positive suppression.
- **Face Collection & LBPH Recognition** (`face_recognition.py`): Guided 40-sample enrollment into `dataset/<name>/`, LBPH training (`trainer/trainer.yml`, `trainer/labels.json`), ROI contrast/variance validation, and calibrated distance thresholding (`50.0` default).
- **Multi-Face Tracking** (`face_tracking.py`): Hybrid `KCF` / `CSRT` / `MIL` / `CENTROID` tracking with persistent IDs, non-overlapping label pills, temporal recognition smoothing, and per-frame identity uniqueness.
- **Streamlit Web Dashboard** (`app.py`, `dashboard_helpers.py`): 6-page local dashboard (*Home Dashboard*, *Live Face Detection*, *Face Recognition*, *Face Tracking*, *Registered Users*, *Attendance History*) with Windows DirectShow (`cv2.CAP_DSHOW`) webcam lifecycle management.
- **Privacy-First Local Attendance** (`attendance_db.py`): Local SQLite storage (`facevista.db`) that records attendance only for registered users with explicit opt-in consent. No facial images or logs are uploaded externally.

## Setup
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

### Launch the Streamlit Dashboard
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

### Command-Line Interface (`main.py`)
```powershell
.\venv\Scripts\python.exe main.py collect --name YourName --samples 40
.\venv\Scripts\python.exe main.py train
.\venv\Scripts\python.exe main.py run
```

## Running Tests
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```
