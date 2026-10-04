import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# AI v0 - HabiLenguahe
# Synthetic FSL landmark classifier prototype
# ============================================================

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

INPUT_SIZE = 63          # 21 landmarks × 3 coordinates (x, y, z)
HIDDEN_SIZE = 128
NUM_CLASSES = 3
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

NUM_SAMPLES = 900


# ------------------------------------------------------------
# 2. Create structured synthetic landmark dataset
# ------------------------------------------------------------

# This is NOT real FSL data.
#
# We are creating artificial landmark patterns so that
# the neural network has an actual relationship to learn.
#
# Each class represents a temporary "sign":
#
# Class 0 = Sign A
# Class 1 = Sign B
# Class 2 = Sign C
#
# Each sample contains:
# 21 landmarks × 3 coordinates = 63 features.


samples_per_class = NUM_SAMPLES // NUM_CLASSES


# Create three different landmark patterns.

pattern_class_0 = torch.zeros(INPUT_SIZE)

pattern_class_1 = torch.ones(INPUT_SIZE)

pattern_class_2 = torch.full(
    (INPUT_SIZE,),
    2.0
)


# Add random variation around each pattern.

noise_level = 0.15

class_0_data = (
    pattern_class_0
    + torch.randn(
        samples_per_class,
        INPUT_SIZE
    ) * noise_level
)

class_1_data = (
    pattern_class_1
    + torch.randn(
        samples_per_class,
        INPUT_SIZE
    ) * noise_level
)

class_2_data = (
    pattern_class_2
    + torch.randn(
        samples_per_class,
        INPUT_SIZE
    ) * noise_level
)


# Combine all classes.

X = torch.cat(
    [
        class_0_data,
        class_1_data,
        class_2_data
    ],
    dim=0
)


# Create matching labels.

y = torch.cat(
    [
        torch.zeros(
            samples_per_class,
            dtype=torch.long
        ),

        torch.ones(
            samples_per_class,
            dtype=torch.long
        ),

        torch.full(
            (samples_per_class,),
            2,
            dtype=torch.long
        )
    ]
)


# Shuffle the dataset.

shuffle_indices = torch.randperm(
    NUM_SAMPLES
)

X = X[shuffle_indices]
y = y[shuffle_indices]


# ------------------------------------------------------------
# 3. Split dataset
# ------------------------------------------------------------

train_size = int(NUM_SAMPLES * 0.70)

validation_size = int(
    NUM_SAMPLES * 0.15
)

test_size = (
    NUM_SAMPLES
    - train_size
    - validation_size
)


X_train = X[:train_size]
y_train = y[:train_size]


X_validation = X[
    train_size:
    train_size + validation_size
]

y_validation = y[
    train_size:
    train_size + validation_size
]


X_test = X[
    train_size + validation_size:
]

y_test = y[
    train_size + validation_size:
]


# ------------------------------------------------------------
# 4. Create PyTorch datasets
# ------------------------------------------------------------

train_dataset = TensorDataset(
    X_train,
    y_train
)

validation_dataset = TensorDataset(
    X_validation,
    y_validation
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

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ------------------------------------------------------------
# 5. Define the neural network
# ------------------------------------------------------------

class FSLClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                INPUT_SIZE,
                HIDDEN_SIZE
            ),

            nn.ReLU(),

            nn.Linear(
                HIDDEN_SIZE,
                64
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                NUM_CLASSES
            )
        )

    def forward(self, x):
        return self.network(x)


# ------------------------------------------------------------
# 6. Create model
# ------------------------------------------------------------

model = FSLClassifier()


print("===================================")
print("HabiLenguahe AI v0")
print("===================================")

print(
    f"Input features: {INPUT_SIZE}"
)

print(
    f"Number of classes: {NUM_CLASSES}"
)

print(
    f"Training samples: {len(train_dataset)}"
)

print(
    f"Validation samples: "
    f"{len(validation_dataset)}"
)

print(
    f"Testing samples: "
    f"{len(test_dataset)}"
)

print()


# ------------------------------------------------------------
# 7. Loss function and optimizer
# ------------------------------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ------------------------------------------------------------
# 8. Training loop
# ------------------------------------------------------------

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0


    for inputs, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()


    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    model.eval()

    correct = 0
    total = 0


    with torch.no_grad():

        for inputs, labels in validation_loader:

            outputs = model(inputs)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            total += labels.size(0)

            correct += (
                predictions == labels
            ).sum().item()


    validation_accuracy = (
        correct / total
    ) * 100


    average_loss = (
        total_loss / len(train_loader)
    )


    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} "
        f"| Loss: {average_loss:.4f} "
        f"| Validation Accuracy: "
        f"{validation_accuracy:.2f}%"
    )


# ------------------------------------------------------------
# 9. Test the trained model
# ------------------------------------------------------------

model.eval()

correct = 0
total = 0


with torch.no_grad():

    for inputs, labels in test_loader:

        outputs = model(inputs)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        total += labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()


test_accuracy = (
    correct / total
) * 100


print()

print("-----------------------------------")

print(
    f"Test Accuracy: "
    f"{test_accuracy:.2f}%"
)

print("-----------------------------------")


# ------------------------------------------------------------
# 10. Save the model
# ------------------------------------------------------------

model_path = "models/fsl_model_v0.pt"


torch.save(
    model.state_dict(),
    model_path
)


print()

print(
    f"Model saved to: {model_path}"
)