"""Shared ReviewClassifier seam, seeding utility, and prediction/history types."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Protocol

import numpy as np
import torch

from review_classifier.domain import ReviewRecord


@dataclass(frozen=True)
class PredictionResult:
    """Canonical saved-prediction record for one Review."""

    review_id: str
    true_category: str
    predicted_category: str
    language_group: str
    probabilities: dict[str, float]


@dataclass(frozen=True)
class TrainingHistory:
    """Per-epoch training and validation metrics recorded during fit."""

    train_losses: list[float]
    val_losses: list[float]
    val_macro_f1s: list[float]
    best_epoch: int
    best_val_macro_f1: float


class ReviewClassifier(Protocol):
    """Minimal seam shared by all Review classifier adapters."""

    def fit(
        self,
        train_reviews: Sequence[ReviewRecord],
        val_reviews: Sequence[ReviewRecord],
        seed: int,
    ) -> TrainingHistory: ...

    def predict(self, reviews: Sequence[ReviewRecord]) -> list[PredictionResult]: ...

    def save(self, directory: Path) -> None: ...

    @classmethod
    def load(cls, directory: Path) -> ReviewClassifier: ...


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible training runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
