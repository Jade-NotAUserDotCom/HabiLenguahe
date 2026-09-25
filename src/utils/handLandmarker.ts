import {
  FilesetResolver,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

let handLandmarker: HandLandmarker | null = null;

let handLandmarkerPromise:
  | Promise<HandLandmarker>
  | null = null;

export async function createHandLandmarker() {
  if (handLandmarker) {
    return handLandmarker;
  }

  if (handLandmarkerPromise) {
    return handLandmarkerPromise;
  }

  handLandmarkerPromise = (async () => {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.0.1/wasm"
    );

    const landmarker =
      await HandLandmarker.createFromOptions(
        vision,
        {
          baseOptions: {
            modelAssetPath:
              "/models/hand_landmarker.task",
          },

          runningMode: "VIDEO",

          numHands: 2,

          minHandDetectionConfidence: 0.5,

          minHandPresenceConfidence: 0.5,

          minTrackingConfidence: 0.5,
        }
      );

    handLandmarker = landmarker;

    return landmarker;
  })();

  try {
    return await handLandmarkerPromise;
  } catch (error) {
    handLandmarkerPromise = null;
    throw error;
  }
}

export function closeHandLandmarker() {
  if (handLandmarker) {
    handLandmarker.close();
    handLandmarker = null;
  }

  handLandmarkerPromise = null;
}