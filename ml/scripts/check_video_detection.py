
import pandas as pd

CSV_PATH = "ml/dataset/processed/landmarks_both_hands.csv"

df = pd.read_csv(CSV_PATH)

summary = df.groupby(
    ["sign", "participant", "video"]
).agg(
    total_frames=("frame", "count"),
    frames_with_hands=(
        "hand_0_present",
        lambda x: 0
    )
)

summary["frames_with_hands"] = (
    df.assign(
        any_hand=(
            (df["hand_0_present"] == 1) |
            (df["hand_1_present"] == 1)
        )
    )
    .groupby(["sign", "participant", "video"])["any_hand"]
    .sum()
)

summary["detection_rate"] = (
    summary["frames_with_hands"] /
    summary["total_frames"] * 100
)

print("Lowest detection rates:")
print(summary.sort_values("detection_rate").head(15).to_string())

print("\nOverall average detection rate:")
print(f"{summary['detection_rate'].mean():.2f}%")

print("\nTotal videos:", len(summary))
