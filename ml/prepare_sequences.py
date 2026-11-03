
import numpy as np
import pandas as pd
from pathlib import Path

# File locations
INPUT_PATH = Path("ml/dataset/processed/landmarks_both_hands.csv")
OUTPUT_PATH = Path("ml/dataset/processed/sequences.npz")

# Sequence settings
SEQUENCE_LENGTH = 60

def main():
    print("Loading landmark dataset...")

    df = pd.read_csv(INPUT_PATH)

    # Identify landmark coordinate and hand-presence columns
    feature_columns = [
        col for col in df.columns
        if col.startswith("hand_") and (
            "_landmark_" in col or col.endswith("_present")
        )
    ]

    sequences = []
    labels = []
    participants = []
    videos = []

    # Each video is identified by sign, participant, and filename
    grouped = df.groupby(
        ["sign", "participant", "video"],
        sort=True
    )

    print(f"Found {len(grouped)} videos.")
    print("Preparing sequences...")

    for (sign, participant, video), group in grouped:
        group = group.sort_values("frame")

        features = group[feature_columns].to_numpy(dtype=np.float32)

        # Select 60 evenly distributed frames
        indices = np.linspace(
            0,
            len(features) - 1,
            SEQUENCE_LENGTH
        ).astype(int)

        sequence = features[indices]

        sequences.append(sequence)
        labels.append(int(sign))
        participants.append(participant)
        videos.append(video)

    X = np.asarray(sequences, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    participants = np.asarray(participants)
    videos = np.asarray(videos)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        X=X,
        y=y,
        participants=participants,
        videos=videos
    )

    print("\n===== PREPROCESSING COMPLETE =====")
    print("Sequences:", X.shape)
    print("Labels:", y.shape)
    print("Participants:", participants.shape)
    print("Saved to:", OUTPUT_PATH)

    print("\nSign distribution:")
    print(pd.Series(y).value_counts().sort_index())

    print("\nParticipant distribution:")
    print(pd.Series(participants).value_counts().sort_index())


if __name__ == "__main__":
    main()
