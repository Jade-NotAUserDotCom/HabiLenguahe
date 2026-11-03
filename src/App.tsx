
import { useState } from "react";
import Camera from "./components/Camera";
import TranslationResult from "./components/TranslationResult";
import TranslateButton from "./components/TranslateButton";
import "./App.css";

type PredictionResponse = {
  success: boolean;
  class_id: number;
  label: string;
  confidence: number;
};

function App() {
  const [translation, setTranslation] = useState(
    "No translation yet"
  );

  const [captureRequest, setCaptureRequest] = useState(0);
  const [isCapturing, setIsCapturing] = useState(false);

  const handleTranslate = () => {
    if (isCapturing) return;

    setTranslation("Capturing hand landmarks...");
    setIsCapturing(true);
    setCaptureRequest((previous) => previous + 1);
  };

  const handleSequenceCaptured = async (
    sequence: number[][]
  ) => {
    console.log("Full landmark sequence:", sequence);

    console.log("Sequence dimensions:", {
      frames: sequence.length,
      featuresPerFrame: sequence[0]?.length,
    });

    // Validate the captured sequence before sending it.
    if (
      sequence.length !== 60 ||
      sequence.some((frame) => frame.length !== 128)
    ) {
      setTranslation("Invalid landmark sequence. Please try again.");
      setIsCapturing(false);
      return;
    }

    setTranslation("Analyzing sign...");

    try {
      const response = await fetch(
        "http://127.0.0.1:8000/predict",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            sequence: sequence,
          }),
        }
      );

      if (!response.ok) {
        const errorData = await response.json();

        throw new Error(
          errorData.detail || "Prediction request failed."
        );
      }

      const result: PredictionResponse = await response.json();

      console.log("Prediction result:", result);

      setTranslation(
        `${result.label} (${(result.confidence * 100).toFixed(2)}% confidence)`
      );

    } catch (error) {
      console.error("Translation error:", error);

      setTranslation(
        error instanceof Error
          ? `Translation failed: ${error.message}`
          : "Translation failed. Please try again."
      );

    } finally {
      setIsCapturing(false);
    }
  };

  return (
    <div className="app">
      <header className="header">
        <div className="header-content">
          <h1>HabiLenguahe</h1>
          <p>Visual Filipino Sign Language Translator</p>
        </div>
      </header>

      <main className="main-content">
        <section className="translator-card">
          <h2>FSL Translator</h2>

          <p className="instruction">
            Position your hand in front of the camera and perform
            an FSL sign.
          </p>

          <Camera
            captureRequest={captureRequest}
            onSequenceCaptured={handleSequenceCaptured}
          />

          <TranslationResult translation={translation} />

          <TranslateButton onClick={handleTranslate} />
        </section>
      </main>
    </div>
  );
}

export default App;
