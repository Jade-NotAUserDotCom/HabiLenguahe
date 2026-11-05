from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn as nn

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "lstm_deployment.pt"
LABELS_PATH = PROJECT_DIR / "dataset" / "labels.csv"

INPUT_SIZE = 128
HIDDEN_SIZE = 128
NUM_LAYERS = 2
NUM_CLASSES = 11
REQUIRED_FRAMES = 60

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


if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Deployment model not found: {MODEL_PATH}"
    )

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
        "The checkpoint architecture does not match the API."
    )

model = FSL_LSTM().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

mean = torch.tensor(
    checkpoint["mean"],
    dtype=torch.float32,
    device=DEVICE
)

std = torch.tensor(
    checkpoint["std"],
    dtype=torch.float32,
    device=DEVICE
)

print("HabiLenguahe model loaded successfully.")
print("Labels loaded:", len(SIGN_LABELS))
print("Model:", MODEL_PATH)
print("Device:", DEVICE)


app = FastAPI(
    title="HabiLenguahe API",
    description="FSL landmark-based sign recognition API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    sequence: list[list[float]]


@app.get("/")
def home():
    return {
        "message": "HabiLenguahe API is running.",
        "model_loaded": True,
        "classes": NUM_CLASSES,
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        sequence = np.asarray(
            request.sequence,
            dtype=np.float32
        )

        if sequence.shape != (REQUIRED_FRAMES, INPUT_SIZE):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Expected shape ({REQUIRED_FRAMES}, {INPUT_SIZE}), "
                    f"received {sequence.shape}."
                )
            )

        if not np.isfinite(sequence).all():
            raise HTTPException(
                status_code=400,
                detail="Sequence contains invalid numeric values."
            )

        inputs = torch.tensor(
            sequence,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        inputs = (inputs - mean) / std

        with torch.no_grad():
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(
                probabilities,
                dim=1
            )

        class_id = int(predicted_class.item())
        predicted_label = SIGN_LABELS[class_id]

        return {
            "success": True,
            "class_id": class_id,
            "label": predicted_label["label"],
            "category": predicted_label["category"],
            "confidence": float(confidence.item()),
        }

    except HTTPException:
        raise

    except Exception as error:
        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail="An error occurred during prediction."
        )
