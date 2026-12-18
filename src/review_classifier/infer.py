"""Local CPU inference helper for defense demo and CLI predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from review_classifier.domain import ReviewRecord
from review_classifier.models.base import ReviewClassifier
from review_classifier.models.distilbert import DistilBertAdapter
from review_classifier.models.lstm import LstmScratchAdapter


def load_classifier(checkpoint_dir: Path, device: str = "cpu") -> ReviewClassifier:
    """Load either an LSTM or DistilBERT checkpoint transparently."""
    meta = json.loads((checkpoint_dir / "meta.json").read_text(encoding="utf-8"))
    model_type = meta["model_type"]
    if model_type == "lstm_scratch":
        return LstmScratchAdapter.load(checkpoint_dir, device=device)
    if model_type == "distilbert":
        return DistilBertAdapter.load(checkpoint_dir, device=device)
    raise ValueError(f"Unknown saved model_type: {model_type}")


def predict_single_review(
    checkpoint_dir: Path,
    text: str,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run local inference on one new Kazakh, Russian, or mixed Review."""
    classifier = load_classifier(checkpoint_dir, device=device)
    dummy = ReviewRecord(
        review_id="demo",
        text=text,
        category="positive",
        language_group="mixed",
        source="demo",
    )
    pred = classifier.predict([dummy])[0]
    return {
        "text": text,
        "predicted_category": pred.predicted_category,
        "probabilities": pred.probabilities,
    }


def main() -> None:
    """CLI entrypoint for quick single-review CPU inference."""
    parser = argparse.ArgumentParser(description="Classify one new product review on local CPU.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    result = predict_single_review(args.checkpoint, args.text, device=args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
