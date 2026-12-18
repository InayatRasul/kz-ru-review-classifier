"""Baseline 1-layer PyTorch LSTM trained from scratch with train-only vocabulary."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from sklearn.metrics import f1_score
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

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

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9]+")


def tokenize_words(text: str) -> list[str]:
    """Lowercase alphanumeric word tokenizer covering Kazakh, Russian, and Latin scripts."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class LstmConfig:
    """Hyperparameters for the from-scratch 1-layer LSTM baseline."""

    embed_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.3
    max_len: int = 128
    min_freq: int = 1
    batch_size: int = 32
    epochs: int = 15
    lr: float = 1e-3


class _LstmNet(nn.Module):
    """Simple 1-layer LSTM with masked mean-pooling and linear classification head."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids: Tensor) -> Tensor:
        mask = (input_ids != 0).unsqueeze(-1).float()
        embedded = self.embedding(input_ids)
        outputs, _ = self.lstm(embedded)
        summed = (outputs * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / lengths
        return self.classifier(self.dropout(pooled))


class LstmScratchAdapter:
    """ReviewClassifier adapter implementing a 1-layer PyTorch LSTM trained from scratch."""

    def __init__(self, config: LstmConfig | None = None, device: str | None = None) -> None:
        self.config = config or LstmConfig()
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.vocab: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self._net: _LstmNet | None = None

    def _build_vocab(self, train_reviews: Sequence[ReviewRecord]) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for rec in train_reviews:
            counts.update(tokenize_words(rec.text))
        vocab: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for token in sorted(counts.keys()):
            if counts[token] >= self.config.min_freq:
                vocab[token] = len(vocab)
        return vocab

    def _encode_texts(self, texts: Sequence[str]) -> Tensor:
        unk_id = self.vocab[UNK_TOKEN]
        max_len = self.config.max_len
        rows: list[list[int]] = []
        for text in texts:
            ids = [self.vocab.get(tok, unk_id) for tok in tokenize_words(text)[:max_len]]
            if len(ids) < max_len:
                ids.extend([0] * (max_len - len(ids)))
            rows.append(ids)
        return torch.tensor(rows, dtype=torch.long)

    def _make_loader(self, reviews: Sequence[ReviewRecord], shuffle: bool) -> DataLoader[tuple[Tensor, ...]]:
        x = self._encode_texts([r.text for r in reviews])
        y = torch.tensor([CATEGORY_TO_ID[r.category] for r in reviews], dtype=torch.long)
        return DataLoader(TensorDataset(x, y), batch_size=self.config.batch_size, shuffle=shuffle)

    def fit(
        self,
        train_reviews: Sequence[ReviewRecord],
        val_reviews: Sequence[ReviewRecord],
        seed: int,
    ) -> TrainingHistory:
        set_deterministic_seed(seed)
        self.vocab = self._build_vocab(train_reviews)
        self._net = _LstmNet(
            vocab_size=len(self.vocab),
            embed_dim=self.config.embed_dim,
            hidden_dim=self.config.hidden_dim,
            num_classes=len(CATEGORIES),
            dropout=self.config.dropout,
        ).to(self.device)

        train_loader = self._make_loader(train_reviews, shuffle=True)
        val_loader = self._make_loader(val_reviews, shuffle=False)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.config.lr)

        train_losses: list[float] = []
        val_losses: list[float] = []
        val_macro_f1s: list[float] = []
        best_val_f1 = -1.0
        best_epoch = 1
        best_state = deepcopy(self._net.state_dict())

        for epoch in range(1, self.config.epochs + 1):
            self._net.train()
            running_loss = 0.0
            total_train = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                logits = self._net(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * len(batch_y)
                total_train += len(batch_y)

            avg_train_loss = running_loss / max(1, total_train)
            val_loss, val_f1 = self._evaluate_loader(val_loader, criterion)
            train_losses.append(avg_train_loss)
            val_losses.append(val_loss)
            val_macro_f1s.append(val_f1)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                best_state = deepcopy(self._net.state_dict())

        self._net.load_state_dict(best_state)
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
        assert self._net is not None
        self._net.eval()
        total_loss = 0.0
        total_items = 0
        y_true: list[int] = []
        y_pred: list[int] = []
        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                logits = self._net(batch_x)
                loss = criterion(logits, batch_y)
                total_loss += float(loss.item()) * len(batch_y)
                total_items += len(batch_y)
                preds = logits.argmax(dim=-1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(batch_y.cpu().tolist())
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return total_loss / max(1, total_items), macro_f1

    def predict(self, reviews: Sequence[ReviewRecord]) -> list[PredictionResult]:
        if self._net is None:
            raise RuntimeError("Model must be fit or loaded before calling predict.")
        self._net.eval()
        encoded = self._encode_texts([r.text for r in reviews])
        results: list[PredictionResult] = []
        with torch.no_grad():
            for start in range(0, len(reviews), self.config.batch_size):
                chunk_reviews = reviews[start : start + self.config.batch_size]
                chunk_x = encoded[start : start + self.config.batch_size].to(self.device)
                probs = torch.softmax(self._net(chunk_x), dim=-1).cpu().tolist()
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
        if self._net is None:
            raise RuntimeError("Cannot save an unfitted LSTM model.")
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_type": "lstm_scratch",
            "config": asdict(self.config),
            "vocab": self.vocab,
        }
        (directory / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        torch.save(self._net.state_dict(), directory / "weights.pt")

    @classmethod
    def load(cls, directory: Path, device: str | None = None) -> LstmScratchAdapter:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        cfg = LstmConfig(**meta["config"])
        adapter = cls(config=cfg, device=device)
        adapter.vocab = dict(meta["vocab"])
        adapter._net = _LstmNet(
            vocab_size=len(adapter.vocab),
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim,
            num_classes=len(CATEGORIES),
            dropout=cfg.dropout,
        ).to(adapter.device)
        state = torch.load(
            directory / "weights.pt", map_location=adapter.device, weights_only=True
        )
        adapter._net.load_state_dict(state)
        adapter._net.eval()
        return adapter
