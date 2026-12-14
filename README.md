# Sign Language Detection

## Overview

This project detects American Sign Language (ASL) hand gestures using Computer Vision and Machine Learning.

It uses MediaPipe Hand Landmarker to extract hand landmarks and a Random Forest classifier to recognize hand gestures from webcam frames.

The project includes image collection, dataset processing, feature extraction, model training, and real-time sign language detection.

## How It Works

1. Capture hand gesture images using OpenCV and a webcam.
2. Organize the collected images into separate class folders.
3. Use MediaPipe Hand Landmarker to detect 21 hand landmarks in each image.
4. Extract and normalize X and Y coordinates, plus MediaPipe Z depth, to generate 63 numerical features.
5. Save the extracted features and corresponding labels into `data.pickle`.
6. Train a Random Forest classifier using the processed dataset.
7. Load the trained model and detect hand gestures in real time.
8. Display the predicted character, confidence score, hand landmarks, and bounding box.

## Technologies

- Python
- OpenCV
- MediaPipe
- NumPy
- Scikit-learn
- Pickle

## Concepts Practiced

- Computer Vision
- Hand Landmark Detection
- Image Processing
- Data Collection and Preprocessing
- Feature Extraction
- Feature Normalization
- Random Forest Classification
- Real-Time Machine Learning Inference

## Python Requirements

```bash
pip install opencv-python mediapipe numpy scikit-learn
```

Additional setup is required:

- MediaPipe: Download the Hand Landmarker model and place `hand_landmarker.task` in the project directory.
- Dataset: Update the dataset path in `collect_imgs.py` and `create_dataset.py` to match your local directory.
- Model: Run the training script to generate `model.p` before running inference.

## Dataset

The image collection script uses three classes and captures 100 images for each class.

The dataset is organized into separate folders:

```text
dataset/
├── 0/
├── 1/
└── 2/
```

Each folder contains the images belonging to its corresponding class.

The dataset creation script processes these images and extracts hand landmarks using MediaPipe.

Images without detected hand landmarks are skipped.

The extracted dataset is saved as `data.pickle`, containing:

- `data`: Extracted hand landmark features.
- `labels`: Corresponding class labels.

Each image is represented by 63 numerical features (21 landmarks × X, Y, and Z coordinates).

## Run the Project

1. Run `collect_imgs.py` to collect hand gesture images.
2. Run `create_dataset.py` to extract hand landmarks and generate `data.pickle`.
3. Run `train_classifier.py` to train the Random Forest classifier and generate `model.p`.
4. Run `inference_classifier.py` to start real-time sign language detection.
5. Press `Q` to close the webcam window.

## Model

The project uses a Random Forest classifier trained on normalized hand landmark coordinates.

MediaPipe Hand Landmarker is responsible for detecting the hand and extracting its 21 landmarks.

The classifier receives 63 numerical features and predicts the corresponding gesture.

During inference, the system also calculates prediction confidence using the classifier's `predict_proba()` method when available.

## Troubleshooting

- Dataset not found: Check the dataset path in `collect_imgs.py` and `create_dataset.py`.
- Hand Landmarker model not found: Make sure `hand_landmarker.task` exists in the project directory.
- Classifier model not found: Run `train_classifier.py` before starting inference.
- Camera not opening: Check `CAMERA_INDEX` and make sure the webcam is available.
- No hand detected: Make sure the hand is visible to the camera and detection confidence requirements are met.
- Feature mismatch: Ensure that training and inference use the same 63-feature extraction process.

## Author

**Abdullah Alrefai**

AI Student interested in Artificial Intelligence, Machine Learning, and Computer Vision.

GitHub: [abdullahalrefai7](https://github.com/abdullahalrefai7)
