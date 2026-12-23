"""
AI Surveillance Robot (Week 4 Project)
--------------------------------------
OpenCV   -> captures video frames (webcam or video file)
YOLOv8   -> detects objects in each frame in real time
Streamlit-> live video dashboard with stats and an alert log
pyttsx3  -> speaks voice alerts when a watched object appears

Run:  streamlit run app.py
"""

import os
import time
import sys
import subprocess
import tempfile
import datetime
from collections import Counter

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="AI Surveillance Robot", page_icon="🤖", layout="wide")

SNAPSHOT_DIR = "snapshots"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)


# ---------- Cached resources (created once, reused across reruns) ----------

@st.cache_resource
def load_model(model_name: str) -> YOLO:
    # Downloads the weights automatically the first time.
    return YOLO(model_name)


def speak(text: str):
    """Speak in a separate Python process so it never blocks or freezes the video.
    (pyttsx3 inside Streamlit's threads is unreliable on Windows.)"""
    code = (
        "import pyttsx3, sys; e = pyttsx3.init(); e.setProperty('rate', 170); "
        "e.say(sys.argv[1]); e.runAndWait()"
    )
    try:
        subprocess.Popen([sys.executable, "-c", code, text])
    except Exception as e:
        print("Voice alert error:", e)


# ---------- Session state ----------

if "log" not in st.session_state:
    st.session_state.log = []          # list of alert records
if "last_alert" not in st.session_state:
    st.session_state.last_alert = {}   # object name -> last alert time


# ---------- Sidebar controls ----------

st.sidebar.title("🤖 Robot controls")

model_name = st.sidebar.selectbox("YOLOv8 model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
                                  help="n = fastest, m = most accurate")
model = load_model(model_name)
all_classes = list(model.names.values())

source_type = st.sidebar.radio("Video source", ["Webcam", "Video file"])
source = 0
if source_type == "Webcam":
    source = st.sidebar.number_input("Camera index", min_value=0, max_value=5, value=0)
else:
    uploaded = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(uploaded.read())
        source = tmp.name
    else:
        source = None

conf = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.5, 0.05)
alert_classes = st.sidebar.multiselect("Raise alerts for", all_classes,
                                       default=["person", "cell phone", "knife"])
cooldown = st.sidebar.slider("Seconds between repeat alerts", 2, 30, 8)
voice_on = st.sidebar.checkbox("Voice alerts", value=True)
save_snaps = st.sidebar.checkbox("Save snapshot on alert", value=True)

if st.sidebar.button("Clear alert log"):
    st.session_state.log = []
    st.session_state.last_alert = {}

run = st.sidebar.toggle("▶ Start surveillance")


# ---------- Main layout ----------

st.title("AI Surveillance Robot")
st.caption("Real-time object detection with voice alerts")

video_col, info_col = st.columns([3, 1])
frame_ph = video_col.empty()

with info_col:
    status_ph = st.empty()
    fps_ph = st.empty()
    count_ph = st.empty()
    objects_ph = st.empty()
    st.subheader("Alert log")
    log_ph = st.empty()


def render_log():
    if st.session_state.log:
        log_ph.dataframe(pd.DataFrame(st.session_state.log[::-1]), hide_index=True)
    else:
        log_ph.info("No alerts yet.")


render_log()

if not run:
    frame_ph.info("Pick a video source in the sidebar, then switch on **Start surveillance**.")
    st.stop()

if source is None:
    frame_ph.warning("Upload a video file first.")
    st.stop()

cap = cv2.VideoCapture(source)
if not cap.isOpened():
    frame_ph.error("Could not open the video source. Check the camera index or the file.")
    st.stop()

if voice_on:
    speak("Surveillance started")

prev_time = time.time()
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            status_ph.warning("Video stream ended.")
            break

        # 1. Detect objects
        results = model(frame, conf=conf, verbose=False)[0]
        annotated = results.plot()
        names = [model.names[int(c)] for c in results.boxes.cls]
        counts = Counter(names)

        # 2. Check for alerts
        now = time.time()
        new_alert = False
        watched_now = [c for c in counts if c in alert_classes]
        for cls in watched_now:
            if now - st.session_state.last_alert.get(cls, 0) > cooldown:
                st.session_state.last_alert[cls] = now
                n = counts[cls]
                message = f"Alert! {n} {cls}{'s' if n > 1 else ''} detected"
                if voice_on:
                    speak(message)

                snap_path = ""
                if save_snaps:
                    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap_path = os.path.join(SNAPSHOT_DIR, f"{cls.replace(' ', '_')}_{stamp}.jpg")
                    cv2.imwrite(snap_path, annotated)

                st.session_state.log.append({
                    "Time": datetime.datetime.now().strftime("%H:%M:%S"),
                    "Object": cls,
                    "Count": n,
                    "Snapshot": snap_path,
                })
                new_alert = True

        # 3. Update dashboard
        fps = 1 / max(now - prev_time, 1e-6)
        prev_time = now

        frame_ph.image(annotated, channels="BGR")
        if watched_now:
            status_ph.error("🚨 ALERT: " + ", ".join(watched_now))
        else:
            status_ph.success("✅ All clear")
        fps_ph.metric("FPS", f"{fps:.1f}")
        count_ph.metric("Objects in frame", len(names))
        objects_ph.write(", ".join(f"{k}: {v}" for k, v in counts.items()) or "Nothing detected")
        if new_alert:
            render_log()
finally:
    cap.release()