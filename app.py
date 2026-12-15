from pathlib import Path
import pickle
import sys
import threading
import time

import numpy as np

# model.p was serialized with NumPy 2, while MediaPipe requires NumPy < 2.
if not hasattr(np, "_core"):
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.numeric"] = np.core.numeric

import av
import cv2
import mediapipe as mp
import streamlit as st
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "model.p"
TASK_FILE = ROOT / "hand_landmarker.task"

# This mapping must match the labels used when the existing model was trained.
# Update it only if your training labels use a different mapping.
NUMERIC_LABELS = {0: "A", 1: "B", 2: "L"}
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
    (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),
    (18,19),(19,20),(0,17)
]

st.set_page_config(page_title="Sign Language Detection", page_icon="🤟", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_FILE.exists():
        return None
    with MODEL_FILE.open("rb") as f:
        payload = pickle.load(f)
    model = payload["model"]
    if getattr(model, "n_features_in_", 63) != 63:
        raise ValueError("The saved classifier must accept exactly 63 features.")
    return model

def create_landmarker(mode):
    if not TASK_FILE.exists():
        raise FileNotFoundError("hand_landmarker.task is missing from the repository root.")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(TASK_FILE)),
        running_mode=mode,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    return vision.HandLandmarker.create_from_options(options)

def extract_features(hand):
    min_x = min(point.x for point in hand)
    min_y = min(point.y for point in hand)
    values = []
    for point in hand:
        values.extend((point.x - min_x, point.y - min_y, point.z))
    return np.asarray([values], dtype=np.float32)

def predict(model, features):
    raw = model.predict(features)[0]
    if isinstance(raw, (int, np.integer)):
        label = NUMERIC_LABELS.get(int(raw), str(raw))
    else:
        label = str(raw)
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(features)[0])) * 100
    return label, confidence

def draw_landmarks(frame_bgr, hand, label, confidence):
    height, width = frame_bgr.shape[:2]
    points = [(int(p.x * width), int(p.y * height)) for p in hand]
    for start, end in CONNECTIONS:
        cv2.line(frame_bgr, points[start], points[end], (40, 220, 90), 2)
    for point in points:
        cv2.circle(frame_bgr, point, 4, (220, 70, 220), -1)
    xs = [p.x for p in hand]
    ys = [p.y for p in hand]
    x1, y1 = max(0, int(min(xs)*width)-12), max(0, int(min(ys)*height)-12)
    x2, y2 = min(width-1, int(max(xs)*width)+12), min(height-1, int(max(ys)*height)+12)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (40, 220, 90), 2)
    text = label if confidence is None else f"{label} | {confidence:.1f}%"
    cv2.putText(frame_bgr, text, (x1, max(25, y1-10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 220, 90), 2, cv2.LINE_AA)
    return frame_bgr

def predict_image(image_rgb, model):
    with create_landmarker(vision.RunningMode.IMAGE) as detector:
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image_rgb)
        )
        result = detector.detect(mp_image)
    if not result.hand_landmarks:
        return None, None, image_rgb
    hand = result.hand_landmarks[0]
    label, confidence = predict(model, extract_features(hand))
    annotated = draw_landmarks(
        cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR),
        hand, label, confidence
    )
    return label, confidence, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

class SignProcessor(VideoProcessorBase):
    def __init__(self):
        self.model = load_model()
        self.detector = create_landmarker(vision.RunningMode.VIDEO)
        self.lock = threading.Lock()
        self.label = None
        self.confidence = None
        self.last_timestamp = 0

    def recv(self, frame):
        rgb = frame.to_ndarray(format="rgb24")
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb)
        )
        timestamp = max(self.last_timestamp + 1, time.monotonic_ns() // 1_000_000)
        self.last_timestamp = timestamp
        result = self.detector.detect_for_video(mp_image, timestamp)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if result.hand_landmarks and self.model is not None:
            hand = result.hand_landmarks[0]
            label, confidence = predict(self.model, extract_features(hand))
            with self.lock:
                self.label, self.confidence = label, confidence
            bgr = draw_landmarks(bgr, hand, label, confidence)
        else:
            with self.lock:
                self.label, self.confidence = None, None
            cv2.putText(bgr, "No hand detected", (18, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 80, 255), 2)
        return av.VideoFrame.from_ndarray(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), format="rgb24"
        )

    def latest(self):
        with self.lock:
            return self.label, self.confidence

st.title("🤟 Sign Language Detection")
st.caption("ASL alphabet recognition • MediaPipe Hand Landmarks • Existing Random Forest model")

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load model.p: {exc}")
    st.stop()

missing = [p.name for p in (MODEL_FILE, TASK_FILE) if not p.exists()]
if missing:
    st.warning("Required files missing from the repository root: " + ", ".join(missing))
    st.info("Add the existing trained model.p and hand_landmarker.task files to GitHub. This app does not retrain or change your model.")
    st.stop()

if model is None:
    st.error("model.p could not be loaded.")
    st.stop()

camera_tab, image_tab = st.tabs(["📷 Live Camera", "🖼️ Upload Image"])

with camera_tab:
    st.subheader("Live camera")
    st.write("Allow camera access in your browser, then press START.")
    ctx = webrtc_streamer(
        key="asl-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=SignProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if ctx.state.playing and ctx.video_processor:
        @st.fragment(run_every="700ms")
        def show_prediction():
            label, confidence = ctx.video_processor.latest()
            if label:
                st.metric("Predicted sign", label,
                          None if confidence is None else f"{confidence:.1f}% confidence")
            else:
                st.info("Show one hand clearly to the camera.")
        show_prediction()
    st.caption("Live camera requires browser permission and a working WebRTC connection.")

with image_tab:
    uploaded = st.file_uploader("Upload a JPG or PNG hand-sign image",
                               type=["jpg", "jpeg", "png"])
    if uploaded:
        raw = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            st.error("The image could not be opened.")
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            try:
                label, confidence, annotated = predict_image(rgb, model)
                left, right = st.columns(2)
                left.image(rgb, caption="Uploaded image", use_container_width=True)
                right.image(annotated, caption="Hand landmarks and prediction",
                            use_container_width=True)
                if label:
                    st.success(f"Prediction: {label}")
                    if confidence is not None:
                        st.write(f"Model confidence: {confidence:.1f}%")
                else:
                    st.warning("No hand was detected.")
            except Exception as exc:
                st.error(f"Image prediction failed: {exc}")

st.divider()
st.subheader("Build recognized text")
if "recognized_text" not in st.session_state:
    st.session_state.recognized_text = ""
st.text_input("Recognized text", key="recognized_text")
add_col, space_col, delete_col = st.columns(3)
with add_col:
    if st.button("Add latest camera prediction", use_container_width=True):
        if ctx.video_processor:
            latest, _ = ctx.video_processor.latest()
            if latest:
                st.session_state.recognized_text += latest
            else:
                st.warning("No current prediction.")
        else:
            st.warning("Start the camera first.")
with space_col:
    if st.button("Space", use_container_width=True):
        st.session_state.recognized_text += " "
with delete_col:
    if st.button("Delete", use_container_width=True):
        st.session_state.recognized_text = st.session_state.recognized_text[:-1]
