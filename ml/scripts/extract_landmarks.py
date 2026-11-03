
import csv
import math
from pathlib import Path

import cv2
import mediapipe as mp


# HabiLenguahe - FSL-105 Landmark Extraction

SELECTED_SIGN_IDS = {str(i) for i in range(11)}

LANDMARK_COUNT = 21
COORDINATES_PER_HAND = LANDMARK_COUNT * 3

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
DEFAULT_FPS = 30.0

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATASET = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DATASET = PROJECT_ROOT / "dataset" / "processed"
MAPPING_CSV = PROJECT_ROOT / "dataset" / "signer_mapping.csv"

MODEL_PATH = (
    PROJECT_ROOT.parent
    / "public"
    / "models"
    / "hand_landmarker.task"
)

OUTPUT_CSV = PROCESSED_DATASET / "landmarks_both_hands.csv"
TEMP_CSV = OUTPUT_CSV.with_suffix(".csv.tmp")


# Validate paths
if not RAW_DATASET.exists():
    raise FileNotFoundError(f"Dataset not found: {RAW_DATASET}")

if not MAPPING_CSV.exists():
    raise FileNotFoundError(f"Mapping file not found: {MAPPING_CSV}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"MediaPipe model not found: {MODEL_PATH}")

PROCESSED_DATASET.mkdir(parents=True, exist_ok=True)


# Load signer mapping
signer_mapping = {}

with open(MAPPING_CSV, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    required_columns = {
        "sign_id", "start_take", "end_take", "participant"
    }

    if not required_columns.issubset(reader.fieldnames or []):
        raise ValueError("Invalid signer_mapping.csv format.")

    for row in reader:
        sign_id = row["sign_id"].strip()
        start_take = int(row["start_take"])
        end_take = int(row["end_take"])
        participant = row["participant"].strip()

        if not participant:
            raise ValueError(f"Empty participant for sign {sign_id}")

        if start_take > end_take:
            raise ValueError(f"Invalid take range for sign {sign_id}")

        for take_number in range(start_take, end_take + 1):
            key = (sign_id, take_number)

            if key in signer_mapping:
                raise ValueError(f"Overlapping signer mapping: {key}")

            signer_mapping[key] = participant


# Find videos
video_files = []

for sign_id in sorted(SELECTED_SIGN_IDS, key=int):
    sign_folder = RAW_DATASET / sign_id

    if not sign_folder.is_dir():
        print(f"WARNING: Missing sign folder: {sign_folder}")
        continue

    sign_videos = [
        path for path in sign_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and path.stem.isdigit()
    ]

    sign_videos.sort(key=lambda path: int(path.stem))
    video_files.extend(sign_videos)

if not video_files:
    raise SystemExit("No videos found.")


# Validate signer assignments
video_assignments = []

for video_path in video_files:
    sign_id = video_path.parent.name
    take_number = int(video_path.stem)

    participant = signer_mapping.get((sign_id, take_number))

    if participant is None:
        raise ValueError(
            f"No signer mapping for sign {sign_id}, take {take_number}."
        )

    video_assignments.append(
        (video_path, sign_id, participant)
    )


# Prepare CSV columns
csv_header = ["sign", "participant", "video", "frame"]

for hand_slot in range(2):
    for landmark_index in range(LANDMARK_COUNT):
        csv_header.extend([
            f"hand_{hand_slot}_landmark_{landmark_index}_x",
            f"hand_{hand_slot}_landmark_{landmark_index}_y",
            f"hand_{hand_slot}_landmark_{landmark_index}_z"
        ])

csv_header.extend([
    "hand_0_present",
    "hand_1_present"
])


# MediaPipe configuration
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# Assign hands using MediaPipe handedness labels
def assign_hand_slots(results):
    hand_data = [
        [0.0] * COORDINATES_PER_HAND,
        [0.0] * COORDINATES_PER_HAND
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

        if target_slot is not None and not hand_presence[target_slot]:
            hand_data[target_slot] = coordinates
            hand_presence[target_slot] = 1
        else:
            unassigned_hands.append(coordinates)

    # Fill available slots for unknown or duplicate labels
    for coordinates in unassigned_hands:
        for slot in range(2):
            if not hand_presence[slot]:
                hand_data[slot] = coordinates
                hand_presence[slot] = 1
                break

    return hand_data, hand_presence


# Extraction counters
total_frames = 0
total_frames_with_hands = 0
total_frames_without_hands = 0
failed_videos = 0
processed_videos = 0


print("===================================")
print("HabiLenguahe Landmark Extraction")
print("===================================")
print(f"Selected signs: {sorted(SELECTED_SIGN_IDS, key=int)}")
print(f"Videos found: {len(video_assignments)}")
print("MediaPipe mode: IMAGE")
print(f"Output: {OUTPUT_CSV}")
print()


try:
    # Initialize MediaPipe once for the entire extraction
    with HandLandmarker.create_from_options(options) as landmarker:

        with open(
            TEMP_CSV,
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.writer(csv_file)
            writer.writerow(csv_header)

            for video_number, assignment in enumerate(
                video_assignments, start=1
            ):
                video_path, sign_id, participant = assignment

                print(
                    f"[{video_number}/{len(video_assignments)}] "
                    f"Sign {sign_id} | "
                    f"Signer {participant} | "
                    f"{video_path.name}"
                )

                capture = cv2.VideoCapture(str(video_path))

                if not capture.isOpened():
                    print("  WARNING: Could not open video.")
                    failed_videos += 1
                    capture.release()
                    continue

                frame_index = 0
                video_frames_with_hands = 0

                try:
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

                        hand_data, hand_presence = assign_hand_slots(
                            results
                        )

                        row = [
                            sign_id,
                            participant,
                            video_path.name,
                            frame_index
                        ]

                        row.extend(hand_data[0])
                        row.extend(hand_data[1])
                        row.extend(hand_presence)

                        writer.writerow(row)

                        total_frames += 1

                        if any(hand_presence):
                            video_frames_with_hands += 1
                            total_frames_with_hands += 1
                        else:
                            total_frames_without_hands += 1

                        frame_index += 1

                finally:
                    capture.release()

                processed_videos += 1

                print(f"  Frames processed: {frame_index}")
                print(f"  Frames with hands: {video_frames_with_hands}")
                print()

    # Do not replace the previous CSV if any video failed
    if failed_videos:
        raise RuntimeError(
            f"{failed_videos} video(s) failed to open. "
            "The previous output was preserved."
        )

    TEMP_CSV.replace(OUTPUT_CSV)

except Exception:
    if TEMP_CSV.exists():
        TEMP_CSV.unlink()
    raise


# Extraction summary
print("===================================")
print("Extraction complete")
print("===================================")

print(f"Videos found: {len(video_assignments)}")
print(f"Videos processed: {processed_videos}")
print(f"Videos failed to open: {failed_videos}")
print(f"Total frames: {total_frames}")
print(f"Frames with detected hands: {total_frames_with_hands}")
print(f"Frames without detected hands: {total_frames_without_hands}")

if total_frames > 0:
    detection_rate = total_frames_with_hands / total_frames * 100
    print(f"Hand detection rate: {detection_rate:.2f}%")

print(f"\nSaved to: {OUTPUT_CSV}")
