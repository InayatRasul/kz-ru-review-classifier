from __future__ import annotations

import json
from pathlib import Path
import time

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import DistilBertConfig, PreTrainedTokenizerFast

from review_classifier.domain import CATEGORIES, ReviewRecord
from review_classifier.infer import load_classifier, predict_reviews, predict_single_review
from review_classifier.models.distilbert import DistilBertAdapter, DistilBertRunConfig


def _build_tiny_offline_tokenizer(tmp_path: Path) -> PreTrainedTokenizerFast:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "доставка": 4,
        "долгая": 5,
        "курьер": 6,
        "товар": 7,
        "сломан": 8,
        "дефект": 9,
        "другой": 10,
        "размер": 11,
        "отличный": 12,
        "спасибо": 13,
        "тапсырыс": 14,
        "кешігіп": 15,
        "келді": 16,
        "сапасы": 17,
        "нашар": 18,
        "керемет": 19,
        "рахмет": 20,
        "но": 21,
        "жақсы": 22,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok_file = tmp_path / "tiny_tok.json"
    tok.save(str(tok_file))
    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_file),
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    return fast


def _tiny_distilbert_config() -> DistilBertConfig:
    return DistilBertConfig(
        vocab_size=32,
        dim=16,
        n_layers=1,
        n_heads=2,
        hidden_dim=32,
        num_labels=len(CATEGORIES),
    )


def _sample_reviews() -> tuple[list[ReviewRecord], list[ReviewRecord]]:
    train = [
        ReviewRecord("t1", "доставка долгая курьер опоздал", "delivery_problem", "ru", "wb"),
        ReviewRecord("t2", "тапсырыс кешігіп келді курьер", "delivery_problem", "kk", "kaz"),
        ReviewRecord("t3", "товар сломан дефект качество", "quality_problem", "ru", "wb"),
        ReviewRecord("t4", "сапасы нашар товар сломан", "quality_problem", "mixed", "kaz"),
        ReviewRecord("t5", "другой размер товар прислали", "wrong_item", "ru", "wb"),
        ReviewRecord("t6", "другой размер тапсырыс келді", "wrong_item", "mixed", "kaz"),
        ReviewRecord("t7", "отличный товар спасибо рахмет", "positive", "mixed", "wb"),
        ReviewRecord("t8", "керемет сапасы рахмет тапсырыс", "positive", "kk", "kaz"),
    ]
    val = [
        ReviewRecord("v1", "доставка долгая курьер", "delivery_problem", "ru", "wb"),
        ReviewRecord("v2", "товар сломан дефект", "quality_problem", "ru", "wb"),
        ReviewRecord("v3", "другой размер товар", "wrong_item", "ru", "wb"),
        ReviewRecord("v4", "отличный товар спасибо", "positive", "ru", "wb"),
    ]
    return train, val


def test_distilbert_frozen_keeps_encoder_unchanged_and_finetuned_roundtrips_and_infers_fast(
    tmp_path: Path,
) -> None:
    train, val = _sample_reviews()
    tokenizer = _build_tiny_offline_tokenizer(tmp_path)
    hf_cfg = _tiny_distilbert_config()

    # 1. Frozen encoder mode: encoder parameters must stay frozen while head updates
    frozen = DistilBertAdapter(
        config=DistilBertRunConfig(lr=1e-2, epochs=2, batch_size=4, max_len=16, freeze_encoder=True),
        device="cpu",
        hf_config_override=hf_cfg,
        tokenizer_override=tokenizer,
    )
    frozen.fit(train, val, seed=42)
    assert frozen._model is not None
    assert all(not p.requires_grad for p in frozen._model.distilbert.parameters())
    assert any(p.requires_grad for p in frozen._model.classifier.parameters())

    # Verify encoder weights match fresh seed-42 init identically
    torch.manual_seed(42)
    from transformers import DistilBertForSequenceClassification

    ref_model = DistilBertForSequenceClassification(hf_cfg)
    for (n1, p1), (_, p2) in zip(
        frozen._model.distilbert.named_parameters(),
        ref_model.distilbert.named_parameters(),
        strict=True,
    ):
        assert torch.equal(p1.detach().cpu(), p2.detach().cpu()), f"Encoder param changed: {n1}"

    # 2. Full fine-tuning mode: deterministic & save/load round-trip
    ft_a = DistilBertAdapter(
        config=DistilBertRunConfig(lr=1e-2, epochs=2, batch_size=4, max_len=16, freeze_encoder=False),
        device="cpu",
        hf_config_override=hf_cfg,
        tokenizer_override=tokenizer,
    )
    hist_a = ft_a.fit(train, val, seed=42)
    preds_a = ft_a.predict(val)

    ft_b = DistilBertAdapter(
        config=DistilBertRunConfig(lr=1e-2, epochs=2, batch_size=4, max_len=16, freeze_encoder=False),
        device="cpu",
        hf_config_override=hf_cfg,
        tokenizer_override=tokenizer,
    )
    ft_b.fit(train, val, seed=42)
    assert ft_b.predict(val) == preds_a
    assert len(hist_a.train_losses) == 2

    ckpt_dir = tmp_path / "distilbert_ckpt"
    ft_a.save(ckpt_dir)
    assert json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))["model_type"] == "distilbert"

    reloaded = DistilBertAdapter.load(ckpt_dir, device="cpu")
    assert reloaded.predict(val) == preds_a

    # 3. Local CPU single-review inference runs cleanly in well under 1 minute
    t0 = time.perf_counter()
    out = predict_single_review(ckpt_dir, "товар жақсы но доставка кешігіп келді")
    elapsed = time.perf_counter() - t0
    assert elapsed < 60.0
    assert out["predicted_category"] in CATEGORIES
    assert set(out["probabilities"].keys()) == set(CATEGORIES)
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-4

    # 4. Batched helper supports confidence-thresholded routing without reloading weights
    clf = load_classifier(ckpt_dir, device="cpu")
    auto_out = predict_reviews(clf, ["товар жақсы но доставка кешігіп келді"], confidence_threshold=0.0)
    human_out = predict_reviews(clf, ["товар жақсы но доставка кешігіп келді"], confidence_threshold=1.01)
    assert auto_out[0]["routing"] == "auto_route"
    assert human_out[0]["routing"] == "human_review"
    assert auto_out[0]["predicted_category"] == out["predicted_category"]
