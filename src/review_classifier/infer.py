"""Local CPU inference helper for defense demo and CLI predictions."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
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


def predict_reviews(
    classifier: ReviewClassifier,
    texts: Sequence[str],
    confidence_threshold: float = 0.75,
) -> list[dict[str, Any]]:
    """Classify one or more unlabeled Reviews with an already-loaded classifier."""
    records = [
        ReviewRecord(
            review_id=f"demo_{idx}",
            text=text,
            category="positive",
            language_group="mixed",
            source="demo",
        )
        for idx, text in enumerate(texts, start=1)
    ]
    outputs: list[dict[str, Any]] = []
    for rec, pred in zip(records, classifier.predict(records), strict=True):
        top_prob = pred.probabilities[pred.predicted_category]
        outputs.append(
            {
                "text": rec.text,
                "predicted_category": pred.predicted_category,
                "confidence": top_prob,
                "routing": "auto_route" if top_prob >= confidence_threshold else "human_review",
                "probabilities": pred.probabilities,
            }
        )
    return outputs


def predict_single_review(
    checkpoint_dir: Path,
    text: str,
    device: str = "cpu",
    confidence_threshold: float = 0.75,
) -> dict[str, Any]:
    """Run local inference on one new Kazakh, Russian, or mixed Review."""
    classifier = load_classifier(checkpoint_dir, device=device)
    return predict_reviews(classifier, [text], confidence_threshold=confidence_threshold)[0]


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
