
import pickle
import time
from pathlib import Path
from collections import Counter

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / 'data.pickle'
MODEL_PATH = BASE_DIR / 'model.p'

TEST_SIZE = 0.2
RANDOM_STATE = 42

start_time = time.time()


# ==================================================
# 2. LOAD DATASET
# ==================================================

print("\n" + "=" * 55)
print("ASL CLASSIFICATION - MODEL TRAINING")
print("=" * 55)

print("\n[1/6] Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

with open(DATA_PATH, 'rb') as f:
    data_dict = pickle.load(f)

data = np.asarray(data_dict['data'], dtype=np.float32)
labels = np.asarray(data_dict['labels'])

if len(data) == 0:
    raise ValueError("Dataset is empty!")

if len(data) != len(labels):
    raise ValueError("Data and labels have different lengths!")

if data.ndim != 2:
    raise ValueError("Features must be a 2D array!")

if data.shape[1] != 63:
    raise ValueError(
        f"Expected 63 features, but dataset has {data.shape[1]}."
    )

if not np.isfinite(data).all():
    raise ValueError("Dataset contains invalid numerical values!")

print("Dataset loaded successfully!")

print(f"Total samples: {len(data)}")
print(f"Total features: {data.shape[1]}")
print(f"Number of classes: {len(np.unique(labels))}")


# ==================================================
# 3. DISPLAY CLASS DISTRIBUTION
# ==================================================

print("\n[2/6] Analyzing class distribution...")

class_counts = Counter(labels)

for class_name, count in sorted(class_counts.items()):
    print(f"Class {class_name}: {count} samples")

if min(class_counts.values()) < 2:
    raise ValueError(
        "Each class needs at least 2 samples for stratified splitting."
    )

print("\nClass distribution analyzed successfully!")


# ==================================================
# 4. SPLIT DATASET
# ==================================================

print("\n[3/6] Splitting dataset...")

x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=TEST_SIZE,
    shuffle=True,
    stratify=labels,
    random_state=RANDOM_STATE
)

print("Dataset split completed!")

print(f"Training samples: {len(x_train)}")
print(f"Testing samples: {len(x_test)}")


# ==================================================
# 5. TRAIN RANDOM FOREST MODEL
# ==================================================

print("\n[4/6] Training Random Forest model...")

model = RandomForestClassifier(
    n_estimators=500,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

training_start = time.time()

model.fit(x_train, y_train)

training_time = time.time() - training_start

print("Model training completed!")

print(f"Training time: {training_time:.2f} seconds")


# ==================================================
# 6. EVALUATE MODEL
# ==================================================

print("\n[5/6] Evaluating model...")

y_predict = model.predict(x_test)

accuracy = accuracy_score(y_test, y_predict)

print("\nEvaluation completed!")

print("-" * 55)

print(f"Accuracy: {accuracy * 100:.2f}%")

print(f"Correct predictions: {np.sum(y_predict == y_test)}")

print(f"Incorrect predictions: {np.sum(y_predict != y_test)}")

print(f"Total test samples: {len(y_test)}")

print("-" * 55)


# ==================================================
# 7. CLASSIFICATION REPORT
# ==================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_predict,
        zero_division=0
    )
)


# ==================================================
# 8. CONFUSION MATRIX
# ==================================================

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_predict,
    labels=model.classes_
)

print(cm)


# ==================================================
# 9. SAVE TRAINED MODEL
# ==================================================

print("\n[6/6] Saving trained model...")

with open(MODEL_PATH, 'wb') as f:

    pickle.dump(
        {'model': model},
        f
    )

print("Model saved successfully!")

print(f"Model path: {MODEL_PATH}")


# ==================================================
# 10. FINAL SUMMARY
# ==================================================

total_time = time.time() - start_time

print("\n" + "=" * 55)

print("TRAINING PROCESS COMPLETED SUCCESSFULLY!")

print("=" * 55)

print(f"Model: Random Forest")

print(f"Classes: {len(model.classes_)}")

print(f"Features: {data.shape[1]}")

print(f"Training samples: {len(x_train)}")

print(f"Testing samples: {len(x_test)}")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(f"Training time: {training_time:.2f} seconds")

print(f"Total execution time: {total_time:.2f} seconds")

print(f"Saved model: {MODEL_PATH}")

print("=" * 55)

print("\nREADY FOR SIGN LANGUAGE PREDICTION!")
