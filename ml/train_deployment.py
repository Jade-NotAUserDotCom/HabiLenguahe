import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# HabiLenguahe AI v1 - Deployment Model
# Trained using the complete real FSL dataset
# ============================================================

# 1. Configuration

DATA_PATH = Path("ml/dataset/processed/sequences.npz")
MODEL_DIR = Path("ml/models")
MODEL_PATH = MODEL_DIR / "lstm_deployment.pt"

INPUT_SIZE = 128
HIDDEN_SIZE = 128
NUM_LAYERS = 2
NUM_CLASSES = 11

BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)


# 2. Define LSTM model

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


# 3. Load complete dataset

print("Loading complete FSL dataset...")

data = np.load(DATA_PATH)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)

print("Sequences:", X.shape)
print("Labels:", y.shape)

if len(X) == 0:
    raise ValueError("The dataset is empty.")

if len(np.unique(y)) != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} classes, "
        f"but found {len(np.unique(y))}."
    )


# 4. Normalize complete dataset

print("\nCalculating normalization parameters...")

mean = X.mean(axis=(0, 1), keepdims=True)
std = X.std(axis=(0, 1), keepdims=True)

std[std < 1e-6] = 1.0

X = (X - mean) / std


# 5. Convert to PyTorch tensors

X_tensor = torch.tensor(
    X,
    dtype=torch.float32
)

y_tensor = torch.tensor(
    y,
    dtype=torch.long
)

dataset = TensorDataset(
    X_tensor,
    y_tensor
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# 6. Initialize model

print("\nInitializing deployment model...")

model = FSL_LSTM().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# 7. Train using all available videos

print("\nStarting deployment model training...")
print("Device:", DEVICE)
print("Training samples:", len(X))
print("Epochs:", EPOCHS)

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for inputs, labels in loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    if (epoch + 1) % 5 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f}"
        )


# 8. Save deployment model

print("\nSaving deployment model...")

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "num_classes": NUM_CLASSES,
        "training_samples": len(X),
        "epochs": EPOCHS
    },
    MODEL_PATH
)

print("\n===================================")
print("DEPLOYMENT MODEL TRAINING COMPLETE")
print("===================================")
print("Saved to:", MODEL_PATH)
print("Training samples:", len(X))
print("Model architecture: LSTM")
print("Classes:", NUM_CLASSES)
