interface TranslateButtonProps {
  onClick: () => void;
}

function TranslateButton({ onClick }: TranslateButtonProps) {
  return (
    <button
      className="translate-button"
      onClick={onClick}
    >
      Translate
    </button>
  );
}

export default TranslateButton;