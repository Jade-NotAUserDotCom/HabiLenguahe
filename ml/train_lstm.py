import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# HabiLenguahe AI v1 - Real FSL LSTM
# Leave-One-Signer-Out Evaluation
# ============================================================

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

DATA_PATH = Path("ml/dataset/processed/sequences.npz")
MODEL_DIR = Path("ml/models")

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


# ------------------------------------------------------------
# 2. Load real dataset
# ------------------------------------------------------------

print("Loading real FSL dataset...")

data = np.load(DATA_PATH)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)
participants = data["participants"]

print("Sequences:", X.shape)
print("Labels:", y.shape)
print("Participants:", np.unique(participants))


# ------------------------------------------------------------
# 3. Define LSTM model
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 4. LOSO evaluation
# ------------------------------------------------------------

participants_list = np.unique(participants)

all_predictions = []
all_actual = []

for held_out in participants_list:

    print("\n===================================")
    print(f"Testing on Participant {held_out}")
    print("===================================")

    train_mask = participants != held_out
    test_mask = participants == held_out

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # --------------------------------------------------------
    # 5. Normalize using training data only
    # --------------------------------------------------------

    # Fit feature-wise mean and standard deviation using
    # training participants only.

    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)

    std[std < 1e-6] = 1.0

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # --------------------------------------------------------
    # 6. Convert to PyTorch tensors
    # --------------------------------------------------------

    X_train = torch.tensor(
        X_train,
        dtype=torch.float32
    )

    y_train = torch.tensor(
        y_train,
        dtype=torch.long
    )

    X_test = torch.tensor(
        X_test,
        dtype=torch.float32
    )

    y_test = torch.tensor(
        y_test,
        dtype=torch.long
    )

    train_dataset = TensorDataset(
        X_train,
        y_train
    )

    test_dataset = TensorDataset(
        X_test,
        y_test
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # --------------------------------------------------------
    # 7. Initialize model
    # --------------------------------------------------------

    model = FSL_LSTM().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # 8. Training
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for inputs, labels in train_loader:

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

        average_loss = (
            total_loss / len(train_loader)
        )

        if (epoch + 1) % 5 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Loss: {average_loss:.4f}"
            )

    # --------------------------------------------------------
    # 9. Evaluate held-out participant
    # --------------------------------------------------------

    model.eval()

    predictions = []
    actual = []

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(DEVICE)

            outputs = model(inputs)

            predicted = torch.argmax(
                outputs,
                dim=1
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual.extend(
                labels.numpy()
            )

    accuracy = accuracy_score(
        actual,
        predictions
    )

    print(
        f"\nParticipant {held_out} Accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    all_predictions.extend(predictions)
    all_actual.extend(actual)

    # --------------------------------------------------------
    # 10. Save model and normalization parameters
    # --------------------------------------------------------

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
            "held_out_participant": str(held_out)
        },
        MODEL_DIR / f"lstm_test_{held_out}.pt"
    )


# ------------------------------------------------------------
# 11. Overall evaluation
# ------------------------------------------------------------

print("\n===================================")
print("FINAL LOSO RESULTS")
print("===================================")

overall_accuracy = accuracy_score(
    all_actual,
    all_predictions
)

print(
    f"Overall Accuracy: "
    f"{overall_accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        all_actual,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        all_actual,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )
)

print("\nAll experiments completed.")
