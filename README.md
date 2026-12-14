# Real-Time Sign Language Detection

## Overview

This project is a real-time Sign Language Detection system built using Computer Vision and Machine Learning.

It uses MediaPipe to detect hand landmarks from webcam frames and a trained Random Forest classifier to recognize hand gestures and predict the corresponding signs.

The system processes live video, extracts hand landmark coordinates, and displays the predicted character in real time.

## How It Works

1. Capture live video frames using OpenCV.
2. Detect hand landmarks using MediaPipe Hand Landmarker.
3. Extract 21 hand landmarks from the detected hand.
4. Convert landmark coordinates into 42 numerical features (X and Y).
5. Pass the extracted features to the trained Random Forest classifier.
6. Display the predicted sign on the webcam window.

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
- Real-Time Image Processing
- Feature Extraction
- Random Forest Classification
- Machine Learning Inference
- Webcam-Based Recognition

## Installation

Clone the repository:

```bash
git clone https://github.com/abdullahalrefai7/Sign-language-detection.git
```

Navigate to the project directory:

```bash
cd Sign-language-detection
```

Install the required libraries:

```bash
pip install opencv-python mediapipe numpy scikit-learn
```

## Required Model Files

The project requires the following files:

- `model.p`: Trained Random Forest classification model.
- `hand_landmarker.task`: MediaPipe Hand Landmarker model.

Make sure both files are available in the expected project paths before running the inference script.

## Usage

Run the inference script:

```bash
python inference_classifier.py
```

The webcam will start capturing frames and detecting hand gestures in real time.

Press `Q` to close the application.

## Model Information

| Component | Description |
|---|---|
| Hand Detection | MediaPipe Hand Landmarker |
| Classification | Random Forest |
| Hand Landmarks | 21 |
| Input Features | 42 numerical features |
| Feature Coordinates | X and Y |
| Input Source | Webcam |
| Output | Predicted hand gesture |

## Project Structure

```text
Sign-language-detection/
│
├── inference_classifier.py
├── model.p
├── hand_landmarker.task
└── README.md
```

## Future Improvements

- Support for additional sign language gestures.
- Improve classification accuracy.
- Support multiple-hand detection.
- Implement continuous sign recognition.
- Add text-to-speech functionality.

## Author

**Abdullah Alrefai**

AI Student interested in Artificial Intelligence, Machine Learning, and Computer Vision.

GitHub: [abdullahalrefai7](https://github.com/abdullahalrefai7)

## License

This project is intended for educational and research purposes.
