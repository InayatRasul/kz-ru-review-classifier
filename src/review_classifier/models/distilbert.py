"""Fine-tuned / frozen multilingual DistilBERT adapter on the ReviewClassifier seam."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from sklearn.metrics import f1_score
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
    PreTrainedTokenizerBase,
)

from review_classifier.domain import (
    CATEGORIES,
    CATEGORY_TO_ID,
    ID_TO_CATEGORY,
    ReviewRecord,
)
from review_classifier.models.base import (
    PredictionResult,
    TrainingHistory,
    set_deterministic_seed,
)

DEFAULT_MODEL_NAME = "distilbert-base-multilingual-cased"


@dataclass(frozen=True)
class DistilBertRunConfig:
    """Hyperparameters for multilingual DistilBERT fine-tuning or frozen-encoder runs."""

    pretrained_name: str = DEFAULT_MODEL_NAME
    max_len: int = 128
    batch_size: int = 16
    epochs: int = 5
    lr: float = 2e-5
    weight_decay: float = 0.01
    freeze_encoder: bool = False


class DistilBertAdapter:
    """ReviewClassifier adapter wrapping distilbert-base-multilingual-cased."""

    def __init__(
        self,
        config: DistilBertRunConfig | None = None,
        device: str | None = None,
        hf_config_override: DistilBertConfig | None = None,
        tokenizer_override: PreTrainedTokenizerBase | None = None,
    ) -> None:
        self.config = config or DistilBertRunConfig()
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._hf_config_override = hf_config_override
        self._tokenizer: PreTrainedTokenizerBase | None = tokenizer_override
        self._model: DistilBertForSequenceClassification | None = None

    def _ensure_tokenizer(self) -> PreTrainedTokenizerBase:
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.pretrained_name)
        return self._tokenizer

    def _encode(self, texts: Sequence[str]) -> tuple[Tensor, Tensor]:
        tokenizer = self._ensure_tokenizer()
        batch = tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=self.config.max_len,
            return_tensors="pt",
        )
        return batch["input_ids"], batch["attention_mask"]

    def _make_loader(
        self, reviews: Sequence[ReviewRecord], shuffle: bool
    ) -> DataLoader[tuple[Tensor, ...]]:
        input_ids, attention_mask = self._encode([r.text for r in reviews])
        labels = torch.tensor([CATEGORY_TO_ID[r.category] for r in reviews], dtype=torch.long)
        return DataLoader(
            TensorDataset(input_ids, attention_mask, labels),
            batch_size=self.config.batch_size,
            shuffle=shuffle,
        )

    def fit(
        self,
        train_reviews: Sequence[ReviewRecord],
        val_reviews: Sequence[ReviewRecord],
        seed: int,
    ) -> TrainingHistory:
        set_deterministic_seed(seed)
        self._ensure_tokenizer()

        if self._hf_config_override is not None:
            self._model = DistilBertForSequenceClassification(self._hf_config_override)
        else:
            self._model = DistilBertForSequenceClassification.from_pretrained(
                self.config.pretrained_name,
                num_labels=len(CATEGORIES),
            )
        self._model.to(self.device)

        if self.config.freeze_encoder:
            for param in self._model.distilbert.parameters():
                param.requires_grad = False

        trainable_params = [p for p in self._model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        train_loader = self._make_loader(train_reviews, shuffle=True)
        val_loader = self._make_loader(val_reviews, shuffle=False)

        train_losses: list[float] = []
        val_losses: list[float] = []
        val_macro_f1s: list[float] = []
        best_val_f1 = -1.0
        best_epoch = 1
        best_state = deepcopy(self._model.state_dict())

        for epoch in range(1, self.config.epochs + 1):
            self._model.train()
            running_loss = 0.0
            total_train = 0
            for input_ids, attention_mask, labels in train_loader:
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()

                running_loss += float(loss.item()) * len(labels)
                total_train += len(labels)

            avg_train_loss = running_loss / max(1, total_train)
            val_loss, val_f1 = self._evaluate_loader(val_loader, criterion)
            train_losses.append(avg_train_loss)
            val_losses.append(val_loss)
            val_macro_f1s.append(val_f1)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                best_state = deepcopy(self._model.state_dict())

        self._model.load_state_dict(best_state)
        return TrainingHistory(
            train_losses=train_losses,
            val_losses=val_losses,
            val_macro_f1s=val_macro_f1s,
            best_epoch=best_epoch,
            best_val_macro_f1=best_val_f1,
        )

    def _evaluate_loader(
        self, loader: DataLoader[tuple[Tensor, ...]], criterion: nn.Module
    ) -> tuple[float, float]:
        assert self._model is not None
        self._model.eval()
        total_loss = 0.0
        total_items = 0
        y_true: list[int] = []
        y_pred: list[int] = []
        with torch.no_grad():
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                labels = labels.to(self.device)
                outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                total_loss += float(loss.item()) * len(labels)
                total_items += len(labels)
                y_pred.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
                y_true.extend(labels.cpu().tolist())
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return total_loss / max(1, total_items), macro_f1

    def predict(self, reviews: Sequence[ReviewRecord]) -> list[PredictionResult]:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model must be fit or loaded before calling predict.")
        self._model.eval()
        input_ids, attention_mask = self._encode([r.text for r in reviews])
        results: list[PredictionResult] = []
        with torch.no_grad():
            for start in range(0, len(reviews), self.config.batch_size):
                chunk_reviews = reviews[start : start + self.config.batch_size]
                chunk_ids = input_ids[start : start + self.config.batch_size].to(self.device)
                chunk_mask = attention_mask[start : start + self.config.batch_size].to(self.device)
                outputs = self._model(input_ids=chunk_ids, attention_mask=chunk_mask)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().tolist()
                for rec, prob_row in zip(chunk_reviews, probs, strict=True):
                    pred_idx = int(max(range(len(prob_row)), key=lambda i: prob_row[i]))
                    results.append(
                        PredictionResult(
                            review_id=rec.review_id,
                            true_category=rec.category,
                            predicted_category=ID_TO_CATEGORY[pred_idx],
                            language_group=rec.language_group,
                            probabilities={
                                cat: round(float(p), 6)
                                for cat, p in zip(CATEGORIES, prob_row, strict=True)
                            },
                        )
                    )
        return results

    def save(self, directory: Path) -> None:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Cannot save an unfitted DistilBERT model.")
        directory.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "model_type": "distilbert",
            "config": asdict(self.config),
        }
        (directory / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._model.save_pretrained(directory / "hf_model")
        self._tokenizer.save_pretrained(directory / "hf_tokenizer")

    @classmethod
    def load(cls, directory: Path, device: str | None = None) -> DistilBertAdapter:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        cfg = DistilBertRunConfig(**meta["config"])
        tokenizer = AutoTokenizer.from_pretrained(directory / "hf_tokenizer")
        adapter = cls(config=cfg, device=device, tokenizer_override=tokenizer)
        adapter._model = DistilBertForSequenceClassification.from_pretrained(
            directory / "hf_model"
        )
        adapter._model.to(adapter.device)
        adapter._model.eval()
        return adapter
