interface TranslationResultProps {
  translation: string;
}

function TranslationResult({
  translation,
}: TranslationResultProps) {
  return (
    <div className="translation-container">
      <p className="translation-label">Translation</p>

      <div className="translation-result">
        {translation}
      </div>
    </div>
  );
}

export default TranslationResult;