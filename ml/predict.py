import torch
import torch.nn as nn


# ===================================
# HabiLenguahe AI v0 - Prediction
# ===================================

INPUT_SIZE = 63
HIDDEN_SIZE = 128
NUM_CLASSES = 3

MODEL_PATH = "models/fsl_model_v0.pt"


# -----------------------------------
# Define the same model architecture
# -----------------------------------

class FSLClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            nn.ReLU(),

            nn.Linear(HIDDEN_SIZE, 64),
            nn.ReLU(),

            nn.Linear(64, NUM_CLASSES)
        )

    def forward(self, x):
        return self.network(x)


# -----------------------------------
# Load the trained model
# -----------------------------------

model = FSLClassifier()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu"
    )
)

model.eval()


# -----------------------------------
# Create sample landmark data
# -----------------------------------

# A single hand has:
# 21 landmarks × 3 coordinates = 63 values

sample_landmarks = torch.randn(1, INPUT_SIZE)


# -----------------------------------
# Make a prediction
# -----------------------------------

with torch.no_grad():

    outputs = model(sample_landmarks)

    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[0][
        predicted_class
    ].item()


# -----------------------------------
# Display the result
# -----------------------------------

print("===================================")
print("HabiLenguahe AI v0 - Prediction")
print("===================================")

print(f"Input features: {INPUT_SIZE}")

print(
    f"Predicted class: {predicted_class}"
)

print(
    f"Confidence: {confidence * 100:.2f}%"
)

print("-----------------------------------")

print("Class probabilities:")

for class_index in range(NUM_CLASSES):

    probability = probabilities[
        0,
        class_index
    ].item()

    print(
        f"Class {class_index}: "
        f"{probability * 100:.2f}%"
    )