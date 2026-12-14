
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(
    r'C:\Users\dell\Downloads\ASL_Alphabet_Dataset\asl_alphabet_train'
)

MODEL_PATH = BASE_DIR / 'hand_landmarker.task'
OUTPUT_PATH = BASE_DIR / 'data.pickle'

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


# ==========================================
# Check paths
# ==========================================

if not DATA_DIR.is_dir():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATA_DIR}"
    )

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Hand Landmarker model not found: {MODEL_PATH}"
    )


# ==========================================
# MediaPipe Hand Landmarker
# ==========================================

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3
)


# ==========================================
# Dataset Processing
# ==========================================

data = []
labels = []

total_images = 0
skipped_images = 0

with vision.HandLandmarker.create_from_options(options) as landmarker:

    class_dirs = sorted(
        folder for folder in DATA_DIR.iterdir()
        if folder.is_dir()
    )

    if not class_dirs:
        raise ValueError("No class folders found in dataset.")

    for class_dir in class_dirs:

        print(f"\nProcessing class: {class_dir.name}")

        class_count = 0

        image_paths = sorted(
            path for path in class_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        for img_path in image_paths:

            total_images += 1

            # Read image
            img = cv2.imread(str(img_path))

            if img is None:
                skipped_images += 1
                continue

            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            img_rgb = np.ascontiguousarray(img_rgb)

            # Convert to MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=img_rgb
            )

            # Detect hand landmarks
            results = landmarker.detect(mp_image)

            if not results.hand_landmarks:
                skipped_images += 1
                continue

            # Get first detected hand
            hand_landmarks = results.hand_landmarks[0]

            # Extract coordinates
            x_coordinates = [
                landmark.x for landmark in hand_landmarks
            ]

            y_coordinates = [
                landmark.y for landmark in hand_landmarks
            ]

            # Normalize x/y and retain MediaPipe's relative z value
            data_aux = []

            for landmark in hand_landmarks:

                x = landmark.x
                y = landmark.y

                data_aux.append(
                    x - min(x_coordinates)
                )

                data_aux.append(
                    y - min(y_coordinates)
                )
                data_aux.append(landmark.z)

            # Validate features
            if len(data_aux) != 63:
                skipped_images += 1
                continue

            data.append(data_aux)

            labels.append(class_dir.name)

            class_count += 1

        print(f"Extracted {class_count} images")


# ==========================================
# Save Dataset
# ==========================================

if not data:
    raise RuntimeError(
        "No hand landmarks were extracted. "
        "Check your dataset and model."
    )

with open(OUTPUT_PATH, 'wb') as f:

    pickle.dump(
        {
            'data': data,
            'labels': labels
        },
        f
    )


# ==========================================
# Summary
# ==========================================

print("\n" + "=" * 45)
print("DATASET EXTRACTION COMPLETED")
print("=" * 45)

print(f"Total images: {total_images}")
print(f"Successful images: {len(data)}")
print(f"Skipped images: {skipped_images}")
print(f"Number of classes: {len(set(labels))}")
print(f"Features per image: {len(data[0])}")

print(f"\nDataset saved to: {OUTPUT_PATH}")
