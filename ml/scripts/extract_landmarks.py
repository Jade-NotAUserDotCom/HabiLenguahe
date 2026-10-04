import csv
from pathlib import Path

import cv2
import mediapipe as mp


# ============================================================
# HabiLenguahe - Landmark Extraction Prototype
# ============================================================
#
# This script:
#
# Video
#   ↓
# MediaPipe Hand Landmarker
#   ↓
# 21 hand landmarks
#   ↓
# x, y, z coordinates
#   ↓
# 63 numerical features
#   ↓
# CSV file
#
# IMPORTANT:
# This is a prototype for the AI pipeline.
# It is NOT the final FSL dataset processor yet.
#
# The current prototype uses the FIRST detected hand.
# If a video contains two hands, the second hand is ignored.
#
# ============================================================


# ------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------

# ml/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Where the videos will eventually be placed.
RAW_DATASET = PROJECT_ROOT / "dataset" / "raw"

# Where extracted landmark data will be saved.
PROCESSED_DATASET = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
)

# The MediaPipe model we already downloaded
# for the React frontend.
MODEL_PATH = (
    PROJECT_ROOT.parent
    / "public"
    / "models"
    / "hand_landmarker.task"
)

# Output CSV.
OUTPUT_CSV = (
    PROCESSED_DATASET
    / "landmarks.csv"
)


# ------------------------------------------------------------
# 2. Supported video formats
# ------------------------------------------------------------

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv"
}


# ------------------------------------------------------------
# 3. MediaPipe configuration
# ------------------------------------------------------------

BaseOptions = (
    mp.tasks.BaseOptions
)

HandLandmarker = (
    mp.tasks.vision.HandLandmarker
)

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

VisionRunningMode = (
    mp.tasks.vision.RunningMode
)


# ------------------------------------------------------------
# 4. Create output directory
# ------------------------------------------------------------

PROCESSED_DATASET.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# 5. Check model
# ------------------------------------------------------------

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        "MediaPipe hand landmarker model "
        f"was not found:\n{MODEL_PATH}"
    )


# ------------------------------------------------------------
# 6. Find videos
# ------------------------------------------------------------

video_files = []

for path in RAW_DATASET.rglob("*"):

    if (
        path.is_file()
        and path.suffix.lower()
        in VIDEO_EXTENSIONS
    ):

        video_files.append(path)


print("===================================")
print("HabiLenguahe Landmark Extraction")
print("===================================")

print(
    f"Raw dataset: {RAW_DATASET}"
)

print(
    f"Videos found: {len(video_files)}"
)

print(
    f"Output CSV: {OUTPUT_CSV}"
)

print()


# ------------------------------------------------------------
# 7. Stop if no videos exist
# ------------------------------------------------------------

if len(video_files) == 0:

    print(
        "No videos were found."
    )

    print()

    print(
        "The dataset/raw folder is currently empty."
    )

    print(
        "This is expected if you do not have "
        "the FSL dataset yet."
    )

    print()

    print(
        "The script is installed and ready "
        "for the dataset."
    )

    raise SystemExit


# ------------------------------------------------------------
# 8. CSV header
# ------------------------------------------------------------

csv_header = [
    "sign",
    "participant",
    "video",
    "frame"
]


# Add 63 landmark features.
#
# 21 landmarks × 3 coordinates:
#
# landmark_0_x
# landmark_0_y
# landmark_0_z
#
# ...
#
# landmark_20_x
# landmark_20_y
# landmark_20_z

for landmark_index in range(21):

    csv_header.append(
        f"landmark_{landmark_index}_x"
    )

    csv_header.append(
        f"landmark_{landmark_index}_y"
    )

    csv_header.append(
        f"landmark_{landmark_index}_z"
    )


# ------------------------------------------------------------
# 9. Create MediaPipe landmarker
# ------------------------------------------------------------

options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=str(
            MODEL_PATH
        )
    ),

    running_mode=VisionRunningMode.VIDEO,

    num_hands=2,

    min_hand_detection_confidence=0.5,

    min_hand_presence_confidence=0.5,

    min_tracking_confidence=0.5
)


# ------------------------------------------------------------
# 10. Process videos
# ------------------------------------------------------------

total_frames_with_hands = 0


with HandLandmarker.create_from_options(
    options
) as landmarker:

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(
            csv_file
        )

        writer.writerow(
            csv_header
        )


        for video_number, video_path in enumerate(
            video_files,
            start=1
        ):

            print(
                f"[{video_number}/{len(video_files)}] "
                f"Processing: {video_path.name}"
            )


            # ------------------------------------------------
            # Determine dataset labels from folders
            # ------------------------------------------------
            #
            # Expected future structure:
            #
            # raw/
            #   SALAMAT/
            #       participant_01/
            #           video.mp4
            #
            # Therefore:
            #
            # parent.parent.name → sign
            # parent.name        → participant

            participant = (
                video_path.parent.name
            )

            sign = (
                video_path.parent.parent.name
            )


            # ------------------------------------------------
            # Open video
            # ------------------------------------------------

            capture = cv2.VideoCapture(
                str(video_path)
            )

            if not capture.isOpened():

                print(
                    "  WARNING: Could not open video."
                )

                continue


            fps = capture.get(
                cv2.CAP_PROP_FPS
            )

            if fps <= 0:

                fps = 30.0


            frame_index = 0

            video_frames_with_hands = 0


            # ------------------------------------------------
            # Read frames
            # ------------------------------------------------

            while True:

                success, frame = (
                    capture.read()
                )

                if not success:
                    break


                # Convert OpenCV BGR → RGB.
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )


                # Convert frame to MediaPipe Image.
                mp_image = (
                    mp.Image.create_from_array(
                        rgb_frame
                    )
                )


                # Timestamp must increase for VIDEO mode.
                timestamp_ms = int(
                    frame_index
                    / fps
                    * 1000
                )


                # Run MediaPipe.
                results = (
                    landmarker.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )
                )


                # ------------------------------------------------
                # Use the first detected hand
                # ------------------------------------------------

                if (
                    results.hand_landmarks
                    and len(
                        results.hand_landmarks
                    ) > 0
                ):

                    first_hand = (
                        results.hand_landmarks[0]
                    )


                    row = [
                        sign,
                        participant,
                        video_path.name,
                        frame_index
                    ]


                    # Add 21 × 3 landmark values.
                    for landmark in first_hand:

                        row.append(
                            landmark.x
                        )

                        row.append(
                            landmark.y
                        )

                        row.append(
                            landmark.z
                        )


                    writer.writerow(
                        row
                    )


                    video_frames_with_hands += 1

                    total_frames_with_hands += 1


                frame_index += 1


            capture.release()


            print(
                f"  Frames with detected hand: "
                f"{video_frames_with_hands}"
            )


# ------------------------------------------------------------
# 11. Finished
# ------------------------------------------------------------

print()

print("===================================")
print("Extraction complete")
print("===================================")

print(
    f"Total frames with hands: "
    f"{total_frames_with_hands}"
)

print(
    f"Saved landmark data to:"
)

print(
    OUTPUT_CSV
)