import { useEffect, useRef, useState } from "react";
import {
  DrawingUtils,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

import {
  createHandLandmarker,
  closeHandLandmarker,
} from "../utils/handLandmarker";

function Camera() {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const canvasRef =
    useRef<HTMLCanvasElement | null>(null);

  const handLandmarkerRef =
    useRef<HandLandmarker | null>(null);

  const streamRef =
    useRef<MediaStream | null>(null);

  const animationFrameRef =
    useRef<number | null>(null);

  /*
   * Used to prevent the console from being
   * flooded with landmark data every frame.
   */
  const lastLoggedTimeRef =
    useRef<number>(0);

  const [cameraError, setCameraError] =
    useState("");

  const [isLoading, setIsLoading] =
    useState(true);

  const [handTrackingError, setHandTrackingError] =
    useState("");

  const [handDetected, setHandDetected] =
    useState(false);

  useEffect(() => {
    let isMounted = true;

    const startCamera = async () => {
      try {
        setIsLoading(true);

        setCameraError("");
        setHandTrackingError("");

        /*
         * STEP 1:
         * Start the camera.
         */
        const stream =
          await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false,
          });

        if (!isMounted) {
          stream
            .getTracks()
            .forEach((track) => track.stop());

          return;
        }

        streamRef.current = stream;

        const video = videoRef.current;

        if (!video) {
          throw new Error(
            "Video element is not available."
          );
        }

        video.srcObject = stream;

        await video.play();

        /*
         * STEP 2:
         * Load MediaPipe.
         */
        let handLandmarker: HandLandmarker;

        try {
          handLandmarker =
            await createHandLandmarker();
        } catch (error) {
          console.error(
            "MediaPipe initialization error:",
            error
          );

          if (isMounted) {
            setHandTrackingError(
              "Hand tracking could not be loaded, but the camera is still working."
            );

            setIsLoading(false);
          }

          return;
        }

        if (!isMounted) {
          return;
        }

        handLandmarkerRef.current =
          handLandmarker;

        setIsLoading(false);

        /*
         * STEP 3:
         * Begin hand detection.
         */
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

    const detectHands = () => {
      const video = videoRef.current;

      const canvas = canvasRef.current;

      const handLandmarker =
        handLandmarkerRef.current;

      if (
        !video ||
        !canvas ||
        !handLandmarker
      ) {
        return;
      }

      /*
       * Wait until the video has usable dimensions.
       */
      if (
        video.readyState < 2 ||
        video.videoWidth === 0 ||
        video.videoHeight === 0
      ) {
        animationFrameRef.current =
          requestAnimationFrame(detectHands);

        return;
      }

      /*
       * Match canvas resolution to video resolution.
       */
      if (
        canvas.width !== video.videoWidth ||
        canvas.height !== video.videoHeight
      ) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      const ctx = canvas.getContext("2d");

      if (!ctx) {
        return;
      }

      /*
       * Clear the previous frame.
       */
      ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
      );

      try {
        /*
         * Detect the hands in the current frame.
         */
        const results =
          handLandmarker.detectForVideo(
            video,
            performance.now()
          );

        /*
         * Check whether MediaPipe detected
         * at least one hand.
         */
        if (
          results.landmarks &&
          results.landmarks.length > 0
        ) {
          setHandDetected(true);

          /*
           * Draw the landmarks.
           */
          const drawingUtils =
            new DrawingUtils(ctx);

          for (const landmarks of results.landmarks) {
            drawingUtils.drawConnectors(
              landmarks,
              HandLandmarker.HAND_CONNECTIONS,
              {
                color: "#00FF00",
                lineWidth: 4,
              }
            );

            drawingUtils.drawLandmarks(
              landmarks,
              {
                color: "#FF0000",
                lineWidth: 2,
              }
            );
          }

          /*
           * Log landmark coordinates approximately
           * once every second.
           */
          const currentTime =
            performance.now();

          if (
            currentTime -
              lastLoggedTimeRef.current >=
            1000
          ) {
            lastLoggedTimeRef.current =
              currentTime;

            const firstHand =
              results.landmarks[0];

            console.log(
              "Detected hand landmarks:",
              firstHand
            );

            console.log(
              "Number of landmarks:",
              firstHand.length
            );
          }
        } else {
          setHandDetected(false);
        }
      } catch (error) {
        console.error(
          "Hand detection error:",
          error
        );
      }

      /*
       * Continue detecting the next frame.
       */
      animationFrameRef.current =
        requestAnimationFrame(detectHands);
    };

    startCamera();

    return () => {
      isMounted = false;

      /*
       * Stop animation loop.
       */
      if (
        animationFrameRef.current !== null
      ) {
        cancelAnimationFrame(
          animationFrameRef.current
        );
      }

      /*
       * Stop camera.
       */
      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach((track) => track.stop());

        streamRef.current = null;
      }

      /*
       * Close MediaPipe.
       */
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

          <canvas
            ref={canvasRef}
            className="camera-canvas"
          />

          {isLoading && (
            <div className="camera-status">
              <p>
                Loading camera and hand tracking...
              </p>
            </div>
          )}

          {handTrackingError && (
            <div className="camera-status camera-status-warning">
              <p>{handTrackingError}</p>
            </div>
          )}

          {!isLoading &&
            !handTrackingError &&
            handDetected && (
              <div className="camera-status camera-status-detected">
                <p>Hand detected</p>
              </div>
            )}
        </>
      )}
    </div>
  );
}

export default Camera;