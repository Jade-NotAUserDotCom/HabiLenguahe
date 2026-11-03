
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# ============================================================
# HabiLenguahe - LSTM Prediction API
# ============================================================

# 1. Configuration

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "lstm_deployment.pt"

INPUT_SIZE = 128
HIDDEN_SIZE = 128
NUM_LAYERS = 2
NUM_CLASSES = 11

REQUIRED_FRAMES = 60

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 2. Sign labels from the FSL-105 labels.csv

SIGN_LABELS = {
    0: "GOOD MORNING",
    1: "GOOD AFTERNOON",
    2: "GOOD EVENING",
    3: "HELLO",
    4: "HOW ARE YOU",
    5: "IM FINE",
    6: "NICE TO MEET YOU",
    7: "THANK YOU",
    8: "YOURE WELCOME",
    9: "SEE YOU TOMORROW",
    10: "UNDERSTAND",
}


# 3. Define the exact training architecture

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


# 4. Load the trained model and normalization data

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

model.load_state_dict(
    checkpoint["model_state_dict"]
)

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
print("Model:", MODEL_PATH)
print("Device:", DEVICE)


# 5. Create FastAPI application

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


# 6. Define incoming request format

class PredictionRequest(BaseModel):
    sequence: list[list[float]]


# 7. Health check endpoint

@app.get("/")
def home():
    return {
        "message": "HabiLenguahe API is running.",
        "model_loaded": True,
        "classes": NUM_CLASSES,
    }


# 8. Prediction endpoint

@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        sequence = np.asarray(
            request.sequence,
            dtype=np.float32
        )

        # Validate sequence dimensions.
        if sequence.shape != (
            REQUIRED_FRAMES,
            INPUT_SIZE
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Expected shape "
                    f"({REQUIRED_FRAMES}, {INPUT_SIZE}), "
                    f"received {sequence.shape}."
                )
            )

        # Reject invalid numeric values.
        if not np.isfinite(sequence).all():
            raise HTTPException(
                status_code=400,
                detail="Sequence contains invalid numeric values."
            )

        # Add batch dimension: (1, 60, 128).
        inputs = torch.tensor(
            sequence,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        # Apply the same normalization used during training.
        inputs = (inputs - mean) / std

        # Run model inference.
        with torch.no_grad():
            outputs = model(inputs)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted_class = torch.max(
                probabilities,
                dim=1
            )

        class_id = int(predicted_class.item())

        return {
            "success": True,
            "class_id": class_id,
            "label": SIGN_LABELS[class_id],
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
