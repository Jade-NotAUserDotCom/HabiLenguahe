import { useState } from "react";
import Camera from "./components/Camera";
import TranslationResult from "./components/TranslationResult";
import TranslateButton from "./components/TranslateButton";
import "./App.css";

function App() {
  const [translation, setTranslation] = useState(
    "No translation yet"
  );

  const handleTranslate = () => {
    setTranslation("Translation will appear here");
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

          <Camera />

          <TranslationResult translation={translation} />

          <TranslateButton onClick={handleTranslate} />
        </section>
      </main>
    </div>
  );
}

export default App;