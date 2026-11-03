
import { useEffect, useRef, useState } from "react";
import { HandLandmarker } from "@mediapipe/tasks-vision";

import {
  createHandLandmarker,
  closeHandLandmarker,
} from "../utils/handLandmarker";

type CameraProps = {
  captureRequest: number;
  onSequenceCaptured: (sequence: number[][]) => void;
};

const REQUIRED_FRAMES = 60;
const FEATURES_PER_FRAME = 128;

function Camera({
  captureRequest,
  onSequenceCaptured,
}: CameraProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animationFrameRef = useRef<number | null>(null);

  const captureActiveRef = useRef(false);
  const capturedFramesRef = useRef<number[][]>([]);
  const onSequenceCapturedRef = useRef(onSequenceCaptured);

  const [cameraError, setCameraError] = useState("");
  const [isLoading, setIsLoading] = useState(true);
  const [handTrackingError, setHandTrackingError] = useState("");
  const [captureProgress, setCaptureProgress] = useState(0);
  const [captureMessage, setCaptureMessage] = useState("");

  useEffect(() => {
    onSequenceCapturedRef.current = onSequenceCaptured;
  }, [onSequenceCaptured]);

  /*
   * Start a new capture whenever App.tsx
   * increments captureRequest.
   */
  useEffect(() => {
    if (captureRequest === 0) return;

    if (!handLandmarkerRef.current) {
      setCaptureMessage("Hand tracking is not ready yet.");
      return;
    }

    capturedFramesRef.current = [];
    captureActiveRef.current = true;

    setCaptureProgress(0);
    setCaptureMessage("Capturing frames...");
  }, [captureRequest]);

  /*
   * Convert MediaPipe results into the same
   * 128-feature format used by Python.
   */
  const createFeatureFrame = (
    results: ReturnType<HandLandmarker["detectForVideo"]>
  ): number[] => {
    const handData: number[][] = [
      Array(63).fill(0),
      Array(63).fill(0),
    ];

    const handPresence = [0, 0];
    const unassignedHands: number[][] = [];

    for (
      let handIndex = 0;
      handIndex < results.landmarks.length;
      handIndex++
    ) {
      const landmarks = results.landmarks[handIndex];

      const handedness =
        results.handedness?.[handIndex]?.[0]
          ?.categoryName?.trim().toLowerCase() ?? "unknown";

      let targetSlot: number | null = null;

      if (handedness === "left") {
        targetSlot = 0;
      } else if (handedness === "right") {
        targetSlot = 1;
      }

      const coordinates: number[] = [];

      for (const landmark of landmarks) {
        coordinates.push(
          landmark.x,
          landmark.y,
          landmark.z
        );
      }

      if (
        targetSlot !== null &&
        handPresence[targetSlot] === 0
      ) {
        handData[targetSlot] = coordinates;
        handPresence[targetSlot] = 1;
      } else {
        unassignedHands.push(coordinates);
      }
    }

    // Assign unknown or duplicate labels
    // to the next available hand slot.
    for (const coordinates of unassignedHands) {
      for (let slot = 0; slot < 2; slot++) {
        if (handPresence[slot] === 0) {
          handData[slot] = coordinates;
          handPresence[slot] = 1;
          break;
        }
      }
    }

    const features = [
      ...handData[0],
      ...handData[1],
      ...handPresence,
    ];

    if (features.length !== FEATURES_PER_FRAME) {
      throw new Error(
        `Expected ${FEATURES_PER_FRAME} features, received ${features.length}.`
      );
    }

    return features;
  };

  /*
   * Initialize the camera and MediaPipe.
   */
  useEffect(() => {
    let isMounted = true;

    const startCamera = async () => {
      try {
        setIsLoading(true);
        setCameraError("");
        setHandTrackingError("");

        const stream =
          await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false,
          });

        if (!isMounted) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;

        const video = videoRef.current;

        if (!video) {
          throw new Error("Video element is not available.");
        }

        video.srcObject = stream;
        await video.play();

        let handLandmarker: HandLandmarker;

        try {
          handLandmarker = await createHandLandmarker();
        } catch (error) {
          console.error("MediaPipe initialization error:", error);

          if (isMounted) {
            setHandTrackingError(
              "Hand tracking could not be loaded, but the camera is still working."
            );
            setIsLoading(false);
          }

          return;
        }

        if (!isMounted) return;

        handLandmarkerRef.current = handLandmarker;
        setIsLoading(false);

        detectHands();
      } catch (error) {
        console.error("Camera error:", error);

        if (isMounted) {
          setCameraError(
            "Unable to access the camera. Please allow camera permission."
          );
          setIsLoading(false);
        }
      }
    };

    /*
     * Detect hands internally without drawing
     * landmarks or connectors on the camera.
     */
    const detectHands = () => {
      const video = videoRef.current;
      const handLandmarker = handLandmarkerRef.current;

      if (!video || !handLandmarker) return;

      if (
        video.readyState < 2 ||
        video.videoWidth === 0 ||
        video.videoHeight === 0
      ) {
        animationFrameRef.current =
          requestAnimationFrame(detectHands);
        return;
      }

      try {
        const results = handLandmarker.detectForVideo(
          video,
          performance.now()
        );

        /*
         * Capture one feature row per processed video frame.
         * Frames without detected hands are also included.
         */
        if (captureActiveRef.current) {
          const featureFrame = createFeatureFrame(results);

          capturedFramesRef.current.push(featureFrame);

          const frameCount = capturedFramesRef.current.length;
          setCaptureProgress(frameCount);

          if (frameCount >= REQUIRED_FRAMES) {
            captureActiveRef.current = false;

            const sequence = capturedFramesRef.current.slice(
              0,
              REQUIRED_FRAMES
            );

            console.log("Captured sequence:", {
              frames: sequence.length,
              featuresPerFrame: sequence[0]?.length,
              totalFeatures:
                sequence.length * (sequence[0]?.length ?? 0),
            });

            setCaptureMessage("Capture complete!");

            onSequenceCapturedRef.current(sequence);
          }
        }
      } catch (error) {
        console.error("Hand detection or capture error:", error);

        if (captureActiveRef.current) {
          captureActiveRef.current = false;
          capturedFramesRef.current = [];
          setCaptureMessage("Capture failed. Please try again.");
        }
      }

      animationFrameRef.current =
        requestAnimationFrame(detectHands);
    };

    startCamera();

    return () => {
      isMounted = false;

      captureActiveRef.current = false;

      if (animationFrameRef.current !== null) {
        cancelAnimationFrame(animationFrameRef.current);
      }

      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach((track) => track.stop());

        streamRef.current = null;
      }

      handLandmarkerRef.current = null;
      closeHandLandmarker();
    };
  }, []);

  return (
    <div className="camera-container">
      {cameraError ? (
        <div className="camera-error">
          <p>{cameraError}</p>
        </div>
      ) : (
        <>
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className="camera-video"
          />

          {isLoading && (
            <div className="camera-status">
              <p>Loading camera and hand tracking...</p>
            </div>
          )}

          {handTrackingError && (
            <div className="camera-status camera-status-warning">
              <p>{handTrackingError}</p>
            </div>
          )}

          {captureActiveRef.current && (
            <div className="camera-status">
              <p>
                Capturing: {captureProgress}/{REQUIRED_FRAMES}
              </p>
            </div>
          )}

          {captureMessage && (
            <div className="camera-status">
              <p>{captureMessage}</p>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default Camera;
