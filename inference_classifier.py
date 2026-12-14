
import pickle
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / 'model.p'
HAND_MODEL_PATH = BASE_DIR / 'hand_landmarker.task'

CAMERA_INDEX = 0

MIN_DETECTION_CONFIDENCE = 0.3

WINDOW_NAME = 'ASL Sign Language Detection'

# Optional mapping if model was trained with numeric labels
NUMERIC_LABELS = {
    0: 'A',
    1: 'B',
    2: 'L'
}


# ==================================================
# 2. CHECK FILES
# ==================================================

print("=" * 50)
print("ASL REAL-TIME SIGN LANGUAGE DETECTION")
print("=" * 50)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Classifier model not found: {MODEL_PATH}"
    )

if not HAND_MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"MediaPipe model not found: {HAND_MODEL_PATH}"
    )


# ==================================================
# 3. LOAD CLASSIFIER
# ==================================================

print("\n[1/4] Loading Random Forest model...")

with open(MODEL_PATH, 'rb') as f:
    model_dict = pickle.load(f)

model = model_dict['model']

if getattr(model, 'n_features_in_', 63) != 63:
    raise ValueError(
        f"Expected 63 features, but model expects "
        f"{model.n_features_in_}."
    )

print("Classifier loaded successfully!")


# ==================================================
# 4. INITIALIZE MEDIAPIPE TASKS
# ==================================================

print("\n[2/4] Initializing MediaPipe Hand Landmarker...")

base_options = python.BaseOptions(
    model_asset_path=str(HAND_MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_hand_presence_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=0.3
)

print("MediaPipe initialized successfully!")


# ==================================================
# 5. HAND CONNECTIONS
# ==================================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==================================================
# 6. OPEN CAMERA
# ==================================================

print("\n[3/4] Opening camera...")

cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not cap.isOpened():
    raise RuntimeError(
        f"Cannot open camera {CAMERA_INDEX}. "
        "Try CAMERA_INDEX = 1."
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera opened successfully!")


# ==================================================
# 7. REAL-TIME DETECTION
# ==================================================

print("\n[4/4] Starting real-time detection...")

print("Press Q to exit.")

last_timestamp = -1

try:

    with vision.HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:

            # --------------------------------------
            # Read camera frame
            # --------------------------------------

            ret, frame = cap.read()

            if not ret or frame is None:
                print("Failed to capture frame!")
                break

            H, W, _ = frame.shape

            # --------------------------------------
            # Convert BGR to RGB
            # --------------------------------------

            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame_rgb = np.ascontiguousarray(frame_rgb)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame_rgb
            )

            # --------------------------------------
            # Detect hands
            # --------------------------------------

            timestamp_ms = time.monotonic_ns() // 1_000_000

            if timestamp_ms <= last_timestamp:
                timestamp_ms = last_timestamp + 1

            last_timestamp = timestamp_ms

            results = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # --------------------------------------
            # Process detected hand
            # --------------------------------------

            if results.hand_landmarks:

                hand_landmarks = results.hand_landmarks[0]

                x_coordinates = [
                    landmark.x
                    for landmark in hand_landmarks
                ]

                y_coordinates = [
                    landmark.y
                    for landmark in hand_landmarks
                ]

                min_x = min(x_coordinates)
                min_y = min(y_coordinates)

                max_x = max(x_coordinates)
                max_y = max(y_coordinates)

                # ----------------------------------
                # Extract 63 features (x, y, z per landmark)
                # ----------------------------------

                data_aux = []

                for landmark in hand_landmarks:

                    x = landmark.x
                    y = landmark.y

                    data_aux.append(x - min_x)
                    data_aux.append(y - min_y)
                data_aux.append(landmark.z)

                if len(data_aux) != 63:
                    raise ValueError("Expected 63 hand features.")

                features = np.asarray(
                    [data_aux],
                    dtype=np.float32
                )

                # ----------------------------------
                # Predict sign language
                # ----------------------------------

                prediction = model.predict(features)

                predicted_label = prediction[0]

                if isinstance(
                    predicted_label,
                    (int, np.integer)
                ):

                    predicted_character = NUMERIC_LABELS.get(
                        int(predicted_label),
                        str(predicted_label)
                    )

                else:

                    predicted_character = str(
                        predicted_label
                    )

                # ----------------------------------
                # Prediction confidence
                # ----------------------------------

                confidence = None

                if hasattr(model, 'predict_proba'):

                    probabilities = model.predict_proba(
                        features
                    )[0]

                    confidence = float(
                        np.max(probabilities)
                    ) * 100

                # ----------------------------------
                # Draw hand connections
                # ----------------------------------

                points = []

                for landmark in hand_landmarks:

                    px = int(landmark.x * W)
                    py = int(landmark.y * H)

                    points.append((px, py))

                for start, end in HAND_CONNECTIONS:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        3
                    )

                for point in points:

                    cv2.circle(
                        frame,
                        point,
                        5,
                        (255, 0, 255),
                        -1
                    )

                # ----------------------------------
                # Bounding box
                # ----------------------------------

                margin = 15

                x1 = max(
                    0,
                    int(min_x * W) - margin
                )

                y1 = max(
                    0,
                    int(min_y * H) - margin
                )

                x2 = min(
                    W - 1,
                    int(max_x * W) + margin
                )

                y2 = min(
                    H - 1,
                    int(max_y * H) + margin
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )

                # ----------------------------------
                # Display prediction
                # ----------------------------------

                cv2.rectangle(
                    frame,
                    (x1, max(0, y1 - 65)),
                    (min(W - 1, x1 + 300), y1),
                    (0, 255, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    predicted_character,
                    (x1 + 10, max(25, y1 - 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA
                )

                if confidence is not None:

                    cv2.putText(
                        frame,
                        f'Confidence: {confidence:.1f}%',
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

            else:

                cv2.putText(
                    frame,
                    'No hand detected',
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # --------------------------------------
            # Show camera
            # --------------------------------------

            cv2.imshow(
                WINDOW_NAME,
                frame
            )

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


finally:

    cap.release()

    cv2.destroyAllWindows()

print("\nDetection stopped successfully!")
