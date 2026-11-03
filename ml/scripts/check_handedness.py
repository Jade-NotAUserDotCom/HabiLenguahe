
from pathlib import Path
from collections import Counter

import cv2
import mediapipe as mp


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = PROJECT_ROOT / "dataset" / "raw" / "7" / "0.MOV"

MODEL_PATH = (
    PROJECT_ROOT.parent
    / "public"
    / "models"
    / "hand_landmarker.task"
)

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

counts = Counter()
total_frames = 0
frames_with_one_hand = 0
frames_with_two_hands = 0
frames_without_hands = 0

capture = cv2.VideoCapture(str(VIDEO_PATH))

if not capture.isOpened():
    raise RuntimeError(f"Could not open {VIDEO_PATH}")

try:
    with HandLandmarker.create_from_options(options) as landmarker:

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

            total_frames += 1

            detected_hands = len(results.hand_landmarks)

            if detected_hands == 0:
                frames_without_hands += 1
            elif detected_hands == 1:
                frames_with_one_hand += 1
            elif detected_hands == 2:
                frames_with_two_hands += 1

            for hands in results.handedness:
                if hands:
                    label = hands[0].category_name
                    counts[label] += 1

finally:
    capture.release()

print("Total frames:", total_frames)
print("Handedness detections:")

for label, count in counts.items():
    print(f"{label}: {count}")

print("\nFrame detection breakdown:")
print("Frames with no hands:", frames_without_hands)
print("Frames with one hand:", frames_with_one_hand)
print("Frames with two hands:", frames_with_two_hands)
