"""Standalone model-free evaluator, plotter, and error extractor for saved predictions."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path
import statistics
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from review_classifier.data import load_reviews_csv
from review_classifier.domain import CATEGORIES, LANGUAGE_GROUPS, ReviewRecord
from review_classifier.models.base import PredictionResult

PREDICTION_COLUMNS: tuple[str, ...] = (
    "review_id",
    "true_category",
    "predicted_category",
    "language_group",
    *(f"prob_{c}" for c in CATEGORIES),
)


def save_predictions_csv(predictions: Sequence[PredictionResult], path: Path) -> None:
    """Save canonical test-set predictions to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(PREDICTION_COLUMNS))
        writer.writeheader()
        for p in predictions:
            row: dict[str, Any] = {
                "review_id": p.review_id,
                "true_category": p.true_category,
                "predicted_category": p.predicted_category,
                "language_group": p.language_group,
            }
            for cat in CATEGORIES:
                row[f"prob_{cat}"] = f"{p.probabilities[cat]:.6f}"
            writer.writerow(row)


def load_predictions_csv(path: Path) -> list[PredictionResult]:
    """Load canonical test-set predictions from CSV without touching any model."""
    results: list[PredictionResult] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            probs = {cat: float(row[f"prob_{cat}"]) for cat in CATEGORIES}
            results.append(
                PredictionResult(
                    review_id=row["review_id"],
                    true_category=row["true_category"],
                    predicted_category=row["predicted_category"],
                    language_group=row["language_group"],
                    probabilities=probs,
                )
            )
    return results


def evaluate_predictions(
    predictions: Sequence[PredictionResult],
    min_group_size: int = 20,
) -> dict[str, Any]:
    """Recompute accuracy, macro-F1, confusion matrix, and per-Language Group metrics."""
    y_true = [p.true_category for p in predictions]
    y_pred = [p.predicted_category for p in predictions]
    labels = list(CATEGORIES)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    prec, rec, f1s, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_category: dict[str, dict[str, Any]] = {}
    for idx, cat in enumerate(labels):
        per_category[cat] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1s[idx]),
            "support": int(support[idx]),
        }

    by_language_group: dict[str, dict[str, Any]] = {}
    for lang in LANGUAGE_GROUPS:
        group_preds = [p for p in predictions if p.language_group == lang]
        count = len(group_preds)
        if count < min_group_size:
            by_language_group[lang] = {
                "count": count,
                "score_suppressed": True,
                "accuracy": None,
                "macro_f1": None,
                "examples": [
                    {
                        "review_id": p.review_id,
                        "true_category": p.true_category,
                        "predicted_category": p.predicted_category,
                        "correct": p.true_category == p.predicted_category,
                    }
                    for p in group_preds
                ],
            }
        else:
            gt = [p.true_category for p in group_preds]
            gp = [p.predicted_category for p in group_preds]
            present_labels = [c for c in labels if c in set(gt) or c in set(gp)]
            by_language_group[lang] = {
                "count": count,
                "score_suppressed": False,
                "accuracy": float(accuracy_score(gt, gp)),
                "macro_f1": float(
                    f1_score(gt, gp, labels=present_labels, average="macro", zero_division=0)
                ),
            }

    return {
        "n_samples": len(predictions),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "categories": labels,
        "confusion_matrix": cm,
        "per_category": per_category,
        "by_language_group": by_language_group,
    }


def aggregate_multi_seed(values: Sequence[float]) -> dict[str, float | int]:
    """Compute mean and sample standard deviation across random seeds."""
    n = len(values)
    if n == 0:
        raise ValueError("Cannot aggregate an empty sequence of seed metrics.")
    mean_val = float(statistics.mean(values))
    std_val = float(statistics.stdev(values)) if n >= 2 else 0.0
    return {"n": n, "mean": mean_val, "std": std_val}


def extract_errors_by_language(
    predictions: Sequence[PredictionResult],
    reviews_by_id: Mapping[str, ReviewRecord],
) -> dict[str, list[dict[str, Any]]]:
    """Extract misclassified Reviews grouped separately by Language Group."""
    grouped: dict[str, list[dict[str, Any]]] = {lang: [] for lang in LANGUAGE_GROUPS}
    for p in predictions:
        if p.true_category == p.predicted_category:
            continue
        rec = reviews_by_id.get(p.review_id)
        grouped[p.language_group].append(
            {
                "review_id": p.review_id,
                "text": rec.text if rec is not None else "",
                "source": rec.source if rec is not None else "",
                "true_category": p.true_category,
                "predicted_category": p.predicted_category,
                "predicted_prob": p.probabilities[p.predicted_category],
                "true_prob": p.probabilities[p.true_category],
            }
        )
    return grouped


def plot_loss_curves(
    histories_by_label: Mapping[str, Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Plot training and validation Cross-Entropy loss curves for main models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_models = len(histories_by_label)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 4.0), squeeze=False)
    for ax, (label, hist) in zip(axes[0], histories_by_label.items(), strict=True):
        epochs = list(range(1, len(hist["train_losses"]) + 1))
        ax.plot(epochs, hist["train_losses"], marker="o", label="Train Loss")
        ax.plot(epochs, hist["val_losses"], marker="s", label="Val Loss")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    output_path: Path,
    title: str = "Test Confusion Matrix",
) -> None:
    """Save a readable 4x4 confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    short_labels = ["delivery", "quality", "wrong_item", "positive"]
    ax.set_xticks(range(len(short_labels)))
    ax.set_yticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=25, ha="right")
    ax.set_yticklabels(short_labels)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    ax.set_title(title, fontsize=11, pad=10)
    max_val = max((max(row) for row in cm), default=1)
    for i, row in enumerate(cm):
        for j, val in enumerate(row):
            color = "white" if val > max_val / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_report_figures(
    per_run: Mapping[str, Mapping[str, Any]],
    histories_dir: Path,
    figures_dir: Path,
) -> list[Path]:
    """Generate loss-curve and confusion-matrix PNGs strictly from saved histories and metrics."""
    written: list[Path] = []
    history_specs: tuple[tuple[str, str], ...] = (
        ("LSTM Scratch (seed=42, lr=1e-3)", "history_lstm_scratch_seed42.json"),
        ("DistilBERT Fine-tuned (seed=42, lr=2e-5)", "history_distilbert_finetuned_seed42.json"),
        ("Negative Result: DistilBERT High LR (lr=5e-4)", "history_distilbert_high_lr_seed42.json"),
    )
    histories_by_label: dict[str, dict[str, Any]] = {}
    for label, filename in history_specs:
        path = histories_dir / filename
        if path.exists():
            histories_by_label[label] = json.loads(path.read_text(encoding="utf-8"))
    if histories_by_label:
        loss_path = figures_dir / "loss_curves.png"
        plot_loss_curves(histories_by_label, loss_path)
        written.append(loss_path)

    cm_specs: tuple[tuple[str, str, str], ...] = (
        (
            "distilbert_finetuned_seed42",
            "cm_distilbert_seed42.png",
            "DistilBERT Fine-tuned (seed=42) — Test Confusion Matrix",
        ),
        (
            "lstm_scratch_seed42",
            "cm_lstm_seed42.png",
            "LSTM Scratch (seed=42) — Test Confusion Matrix",
        ),
    )
    for run_id, filename, title in cm_specs:
        if run_id in per_run:
            out_path = figures_dir / filename
            plot_confusion_matrix(per_run[run_id]["confusion_matrix"], out_path, title=title)
            written.append(out_path)
    return written


def main() -> None:
    """CLI entrypoint to recompute all reported metrics from saved prediction CSVs."""
    parser = argparse.ArgumentParser(
        description="Recompute all metrics from saved test-set predictions without loading models."
    )
    parser.add_argument("--predictions-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/metrics"))
    parser.add_argument("--histories-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reviews_by_id = (
        {r.review_id: r for r in load_reviews_csv(args.test_csv)}
        if args.test_csv.exists()
        else {}
    )

    per_run: dict[str, dict[str, Any]] = {}
    grouped_f1: dict[str, list[float]] = {}
    grouped_acc: dict[str, list[float]] = {}

    for pred_file in sorted(args.predictions_dir.glob("*.csv")):
        run_id = pred_file.stem
        preds = load_predictions_csv(pred_file)
        metrics = evaluate_predictions(preds)
        per_run[run_id] = metrics
        model_key = run_id.rsplit("_seed", 1)[0]
        grouped_f1.setdefault(model_key, []).append(metrics["macro_f1"])
        grouped_acc.setdefault(model_key, []).append(metrics["accuracy"])

        if reviews_by_id:
            errors = extract_errors_by_language(preds, reviews_by_id)
            (args.output_dir / f"errors_{run_id}.json").write_text(
                json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    multi_seed_summary = {
        model_key: {
            "macro_f1": aggregate_multi_seed(f1_vals),
            "accuracy": aggregate_multi_seed(grouped_acc[model_key]),
        }
        for model_key, f1_vals in grouped_f1.items()
    }

    summary = {"per_run": per_run, "multi_seed": multi_seed_summary}
    (args.output_dir / "recomputed_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.figures_dir is not None:
        generate_report_figures(per_run, args.histories_dir, args.figures_dir)
    print(json.dumps(multi_seed_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
