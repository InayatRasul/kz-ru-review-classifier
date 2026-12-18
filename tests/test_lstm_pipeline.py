from __future__ import annotations

from pathlib import Path

from review_classifier.domain import CATEGORIES, ReviewRecord
from review_classifier.models.lstm import LstmConfig, LstmScratchAdapter


def _build_fixture_splits() -> tuple[list[ReviewRecord], list[ReviewRecord], list[ReviewRecord]]:
    train = [
        ReviewRecord("tr1", "Доставка очень долгая курьер опоздал на неделю", "delivery_problem", "ru", "wb"),
        ReviewRecord("tr2", "Тапсырыс бір апта кешігіп келді курьер жоқ", "delivery_problem", "kk", "kaz"),
        ReviewRecord("tr3", "Товар сломанный дефект корпус треснул сразу после покупки", "quality_problem", "ru", "wb"),
        ReviewRecord("tr4", "Сапасы өте нашар бір күнде сынып қалды жарамсыз", "quality_problem", "kk", "kaz"),
        ReviewRecord("tr5", "Прислали другой цвет и неправильный размер вместо заказанного", "wrong_item", "ru", "wb"),
        ReviewRecord("tr6", "Басқа тауар келді өлшемі дұрыс емес қате жіберген", "wrong_item", "kk", "kaz"),
        ReviewRecord("tr7", "Отличный качественный товар рекомендую всем покупателям спасибо", "positive", "ru", "wb"),
        ReviewRecord("tr8", "Керемет сапалы тауар бәрі ұнады көп рахмет сіздерге", "positive", "kk", "kaz"),
    ]
    val = [
        ReviewRecord("v1", "Доставка опоздала курьер не приехал валидационныйтокен", "delivery_problem", "ru", "wb"),
        ReviewRecord("v2", "Товар сломанный качество плохое сразу треснул", "quality_problem", "ru", "wb"),
        ReviewRecord("v3", "Прислали другой размер ошибочный товар", "wrong_item", "ru", "wb"),
        ReviewRecord("v4", "Отличный товар рекомендую спасибо большое", "positive", "ru", "wb"),
    ]
    test = [
        ReviewRecord("te1", "Доставка долгая очень тестсекреттокен курьер опоздал", "delivery_problem", "ru", "flip"),
        ReviewRecord("te2", "Товар жақсы но доставка кешігіп келді", "delivery_problem", "mixed", "flip"),
        ReviewRecord("te3", "Сапасы нашар бір күнде сынып қалды", "quality_problem", "kk", "flip"),
        ReviewRecord("te4", "Отличный качественный товар рекомендую всем", "positive", "ru", "flip"),
    ]
    return train, val, test


def test_lstm_adapter_isolates_train_vocab_is_deterministic_and_roundtrips(tmp_path: Path) -> None:
    train, val, test = _build_fixture_splits()
    cfg = LstmConfig(embed_dim=16, hidden_dim=16, epochs=3, batch_size=4, lr=1e-2, max_len=24)

    model_a = LstmScratchAdapter(cfg)
    hist_a = model_a.fit(train, val, seed=42)
    preds_a = model_a.predict(test)

    # Same seed must produce identical predictions & probabilities
    model_b = LstmScratchAdapter(cfg)
    model_b.fit(train, val, seed=42)
    preds_b = model_b.predict(test)

    assert len(hist_a.train_losses) == 3
    assert len(hist_a.val_losses) == 3
    assert preds_a == preds_b

    # Train-only vocabulary isolation: val/test-only tokens must NOT enter saved vocabulary
    assert "валидационныйтокен" not in model_a.vocab
    assert "тестсекреттокен" not in model_a.vocab
    assert "доставка" in model_a.vocab

    # Probabilities must cover all 4 categories and sum to ~1.0
    for pred in preds_a:
        assert set(pred.probabilities.keys()) == set(CATEGORIES)
        assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4

    # Save and load round-trip must produce identical predictions on CPU
    ckpt_dir = tmp_path / "lstm_ckpt"
    model_a.save(ckpt_dir)
    reloaded = LstmScratchAdapter.load(ckpt_dir)
    assert reloaded.predict(test) == preds_a
