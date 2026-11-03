
import numpy as np
import json
import urllib.request
import urllib.error
from pathlib import Path

# Load the processed dataset
DATASET_PATH = Path("ml/dataset/processed/sequences.npz")

data = np.load(DATASET_PATH)

X = data["X"]
y = data["y"]
participants = data["participants"]
videos = data["videos"]

# Select the first actual video sequence
index = 0

sequence = X[index]

print("===== TEST DATA =====")
print("Sequence shape:", sequence.shape)
print("Actual class ID:", int(y[index]))
print("Participant:", participants[index])
print("Video:", videos[index])

# Prepare the API request
payload = {
    "sequence": sequence.tolist()
}

request = urllib.request.Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("\nSending sequence to HabiLenguahe API...")

try:
    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode())

        print("\n===== API RESPONSE =====")
        print("Status:", response.status)
        print("Prediction:", result["label"])
        print("Predicted class ID:", result["class_id"])
        print("Confidence:", f'{result["confidence"]:.2%}')

except urllib.error.HTTPError as error:
    print("API Error:", error.code)
    print(error.read().decode())

except urllib.error.URLError as error:
    print("Connection Error:", error.reason)
