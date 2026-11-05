
import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "lstm_deployment.pt"
LABELS_PATH = PROJECT_ROOT / "dataset" / "labels.csv"

MEDIAPIPE_MODEL = (
    PROJECT_ROOT.parent
    / "public"
    / "models"
    / "hand_landmarker.task"
)

SEQUENCE_LENGTH = 60

INPUT_SIZE = 128
HIDDEN_SIZE = 128
NUM_LAYERS = 2
NUM_CLASSES = 11

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_labels():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Labels file not found: {LABELS_PATH}"
        )

    labels = {}

    with open(LABELS_PATH, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {"id", "label", "category"}

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "labels.csv must contain id, label, and category columns."
            )

        for row in reader:
            class_id = int(row["id"])
            label = row["label"].strip()
            category = row["category"].strip()

            if class_id in labels:
                raise ValueError(
                    f"Duplicate class ID found: {class_id}"
                )

            if not label or not category:
                raise ValueError(
                    f"Missing label or category for class ID {class_id}."
                )

            labels[class_id] = {
                "label": label,
                "category": category
            }

    required_ids = set(range(NUM_CLASSES))

    if not required_ids.issubset(labels.keys()):
        missing_ids = sorted(required_ids - labels.keys())

        raise ValueError(
            f"Missing labels for model classes: {missing_ids}"
        )

    return labels


SIGN_LABELS = load_labels()


class FSL_LSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=0.3
        )

        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, NUM_CLASSES)
        )

    def forward(self, x):
        output, (hidden, cell) = self.lstm(x)
        final_hidden = hidden[-1]

        return self.classifier(final_hidden)


def assign_hand_slots(results):

    hand_data = [
        [0.0] * 63,
        [0.0] * 63
    ]

    hand_presence = [0, 0]
    unassigned_hands = []

    for hand_index, landmarks in enumerate(results.hand_landmarks):

        label = "unknown"

        if (
            hand_index < len(results.handedness)
            and results.handedness[hand_index]
        ):
            label = (
                results.handedness[hand_index][0]
                .category_name
                .strip()
                .lower()
            )

        if label == "left":
            target_slot = 0
        elif label == "right":
            target_slot = 1
        else:
            target_slot = None

        coordinates = []

        for landmark in landmarks:
            coordinates.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        if (
            target_slot is not None
            and not hand_presence[target_slot]
        ):
            hand_data[target_slot] = coordinates
            hand_presence[target_slot] = 1
        else:
            unassigned_hands.append(coordinates)

    for coordinates in unassigned_hands:
        for slot in range(2):
            if not hand_presence[slot]:
                hand_data[slot] = coordinates
                hand_presence[slot] = 1
                break

    return hand_data, hand_presence


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Deployment model not found: {MODEL_PATH}"
        )

    print("Loading deployment model...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if (
        checkpoint["input_size"] != INPUT_SIZE
        or checkpoint["hidden_size"] != HIDDEN_SIZE
        or checkpoint["num_layers"] != NUM_LAYERS
        or checkpoint["num_classes"] != NUM_CLASSES
    ):
        raise ValueError(
            "The checkpoint architecture does not match the predictor."
        )

    model = FSL_LSTM().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    mean = checkpoint["mean"]
    std = checkpoint["std"]

    print("Model loaded successfully.")

    return model, mean, std


def extract_video_features(video_path):

    if not MEDIAPIPE_MODEL.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {MEDIAPIPE_MODEL}"
        )

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MEDIAPIPE_MODEL)
        ),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    all_features = []

    try:
        with HandLandmarker.create_from_options(options) as landmarker:

            while True:
                success, frame = capture.read()

                if not success:
                    break

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                results = landmarker.detect(mp_image)

                hand_data, hand_presence = assign_hand_slots(results)

                features = (
                    hand_data[0]
                    + hand_data[1]
                    + hand_presence
                )

                all_features.append(features)

    finally:
        capture.release()

    if not all_features:
        raise RuntimeError(
            "No frames could be extracted from the video."
        )

    return np.asarray(
        all_features,
        dtype=np.float32
    )


def prepare_sequence(features):

    print("\nPreparing video sequence...")

    indices = np.linspace(
        0,
        len(features) - 1,
        SEQUENCE_LENGTH
    ).astype(int)

    sequence = features[indices]

    return sequence[np.newaxis, :, :]


def predict(model, sequence, mean, std):

    sequence = (sequence - mean) / std

    inputs = torch.tensor(
        sequence,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(inputs)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=3,
            dim=1
        )

    predicted_class = prediction.item()
    predicted_confidence = confidence.item() * 100
    predicted_label = SIGN_LABELS[predicted_class]

    print("\n===================================")
    print("HABILENGUAHE PREDICTION")
    print("===================================")

    print(f"Predicted Sign: {predicted_label['label']}")
    print(f"Category: {predicted_label['category']}")
    print(f"Confidence: {predicted_confidence:.2f}%")

    print("\nTop 3 Predictions:")

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0]
    ):
        class_id = index.item()
        percentage = probability.item() * 100
        label_data = SIGN_LABELS[class_id]

        print(
            f"{label_data['label']} "
            f"({label_data['category']}): "
            f"{percentage:.2f}%"
        )

    print("===================================")


def main():

    parser = argparse.ArgumentParser(
        description="HabiLenguahe Offline FSL Video Predictor"
    )

    parser.add_argument(
        "video",
        type=Path,
        help="Path to the FSL video to classify"
    )

    args = parser.parse_args()
    video_path = args.video

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    print("===================================")
    print("HabiLenguahe Offline Prediction")
    print("===================================")

    print("Video:", video_path)
    print("Device:", DEVICE)
    print("Labels loaded:", len(SIGN_LABELS))

    model, mean, std = load_model()

    print("\nExtracting hand landmarks...")

    features = extract_video_features(video_path)

    print("Frames extracted:", len(features))
    print("Features per frame:", features.shape[1])

    sequence = prepare_sequence(features)

    print("Prepared sequence:", sequence.shape)

    predict(
        model,
        sequence,
        mean,
        std
    )


if __name__ == "__main__":
    main()
