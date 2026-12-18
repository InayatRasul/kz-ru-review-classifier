"""Unified CLI experiment runner logging every run to experiments/experiment_log.csv."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform
from typing import Any

import torch
import transformers

from review_classifier.data import load_reviews_csv
from review_classifier.evaluate import evaluate_predictions, save_predictions_csv
from review_classifier.models.base import ReviewClassifier
from review_classifier.models.lstm import LstmConfig, LstmScratchAdapter

EXPERIMENT_LOG_COLUMNS: tuple[str, ...] = (
    "run_id",
    "model",
    "seed",
    "lr",
    "epochs",
    "batch_size",
    "freeze_encoder",
    "device",
    "gpu_name",
    "python_version",
    "torch_version",
    "transformers_version",
    "command",
    "best_epoch",
    "best_val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "status",
)

MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "lstm_scratch": {"lr": 1e-3, "epochs": 15, "batch_size": 32, "freeze_encoder": False},
    "distilbert_finetuned": {"lr": 2e-5, "epochs": 5, "batch_size": 16, "freeze_encoder": False},
    "distilbert_frozen": {"lr": 1e-3, "epochs": 5, "batch_size": 16, "freeze_encoder": True},
    "distilbert_high_lr": {"lr": 5e-4, "epochs": 5, "batch_size": 16, "freeze_encoder": False},
}


def _append_experiment_log(log_path: Path, row: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with log_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(EXPERIMENT_LOG_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _build_adapter(
    model_name: str,
    lr: float,
    epochs: int,
    batch_size: int,
    freeze_encoder: bool,
    device: str | None = None,
) -> ReviewClassifier:
    if model_name == "lstm_scratch":
        return LstmScratchAdapter(
            config=LstmConfig(lr=lr, epochs=epochs, batch_size=batch_size),
            device=device,
        )
    if model_name in ("distilbert_finetuned", "distilbert_frozen", "distilbert_high_lr"):
        from review_classifier.models.distilbert import DistilBertAdapter, DistilBertRunConfig

        return DistilBertAdapter(
            config=DistilBertRunConfig(
                lr=lr,
                epochs=epochs,
                batch_size=batch_size,
                freeze_encoder=freeze_encoder,
            ),
            device=device,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def run_single_experiment(
    model_name: str,
    seed: int,
    train_path: Path = Path("data/train.csv"),
    val_path: Path = Path("data/val.csv"),
    test_path: Path = Path("data/test.csv"),
    predictions_path: Path | None = None,
    history_path: Path | None = None,
    log_path: Path = Path("experiments/experiment_log.csv"),
    checkpoint_dir: Path | None = None,
    lr: float | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Train one model configuration, evaluate once on Frozen Test Set, and log everything."""
    if model_name not in MODEL_DEFAULTS:
        raise ValueError(f"Unsupported model '{model_name}'. Expected one of {sorted(MODEL_DEFAULTS)}")

    defaults = MODEL_DEFAULTS[model_name]
    eff_lr = float(lr if lr is not None else defaults["lr"])
    eff_epochs = int(epochs if epochs is not None else defaults["epochs"])
    eff_batch = int(batch_size if batch_size is not None else defaults["batch_size"])
    freeze_encoder = bool(defaults["freeze_encoder"])

    run_id = f"{model_name}_seed{seed}"
    pred_out = predictions_path or Path("predictions") / f"{run_id}.csv"
    hist_out = history_path or Path("experiments") / f"history_{run_id}.json"
    ckpt_out = checkpoint_dir or Path("checkpoints") / run_id

    eff_device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if eff_device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    command = (
        f"python -m review_classifier.run_experiment "
        f"--model {model_name} --seed {seed} --lr {eff_lr} --epochs {eff_epochs} --batch-size {eff_batch}"
    )

    train_reviews = load_reviews_csv(train_path)
    val_reviews = load_reviews_csv(val_path)
    test_reviews = load_reviews_csv(test_path)

    try:
        adapter = _build_adapter(
            model_name=model_name,
            lr=eff_lr,
            epochs=eff_epochs,
            batch_size=eff_batch,
            freeze_encoder=freeze_encoder,
            device=eff_device,
        )
        history = adapter.fit(train_reviews, val_reviews, seed=seed)
        adapter.save(ckpt_out)

        preds = adapter.predict(test_reviews)
        save_predictions_csv(preds, pred_out)
        metrics = evaluate_predictions(preds)

        hist_out.parent.mkdir(parents=True, exist_ok=True)
        hist_out.write_text(
            json.dumps(asdict(history), ensure_ascii=False, indent=2), encoding="utf-8"
        )

        row: dict[str, Any] = {
            "run_id": run_id,
            "model": model_name,
            "seed": seed,
            "lr": eff_lr,
            "epochs": eff_epochs,
            "batch_size": eff_batch,
            "freeze_encoder": freeze_encoder,
            "device": eff_device,
            "gpu_name": gpu_name,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "command": command,
            "best_epoch": history.best_epoch,
            "best_val_macro_f1": round(history.best_val_macro_f1, 6),
            "test_accuracy": round(float(metrics["accuracy"]), 6),
            "test_macro_f1": round(float(metrics["macro_f1"]), 6),
            "status": "ok",
        }
        _append_experiment_log(log_path, row)
        return row
    except Exception as exc:
        fail_row: dict[str, Any] = {
            "run_id": run_id,
            "model": model_name,
            "seed": seed,
            "lr": eff_lr,
            "epochs": eff_epochs,
            "batch_size": eff_batch,
            "freeze_encoder": freeze_encoder,
            "device": eff_device,
            "gpu_name": gpu_name,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "command": command,
            "best_epoch": 0,
            "best_val_macro_f1": 0.0,
            "test_accuracy": 0.0,
            "test_macro_f1": 0.0,
            "status": f"failed: {type(exc).__name__}: {exc}",
        }
        _append_experiment_log(log_path, fail_row)
        raise


def main() -> None:
    """CLI entrypoint for training and logging a single experiment run."""
    parser = argparse.ArgumentParser(description="Run one CSCI1409 Option C experiment.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_DEFAULTS.keys()))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-path", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--val-path", type=Path, default=Path("data/val.csv"))
    parser.add_argument("--test-path", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    row = run_single_experiment(
        model_name=args.model,
        seed=args.seed,
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
