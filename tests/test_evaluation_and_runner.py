from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from review_classifier.data import ReviewRecord, save_reviews_csv
from review_classifier.evaluate import (
    aggregate_multi_seed,
    evaluate_predictions,
    extract_errors_by_language,
    generate_report_figures,
    load_predictions_csv,
    save_predictions_csv,
    summarize_multi_seed,
)
from review_classifier.models.base import PredictionResult
from review_classifier.run_experiment import run_single_experiment


def _pred(rid: str, true_cat: str, pred_cat: str, lang: str) -> PredictionResult:
    probs = {c: 0.05 for c in ("delivery_problem", "quality_problem", "wrong_item", "positive")}
    probs[pred_cat] = 0.85
    return PredictionResult(
        review_id=rid,
        true_category=true_cat,
        predicted_category=pred_cat,
        language_group=lang,
        probabilities=probs,
    )


def test_evaluate_predictions_matches_hand_worked_metrics_and_suppresses_small_language_groups() -> None:
    # Worked 4-sample example:
    # accuracy = 3/4 = 0.75
    # F1: delivery=1.0, quality=2/3, wrong_item=0.0, positive=1.0 -> macro_f1 = 2/3
    worked = [
        _pred("1", "delivery_problem", "delivery_problem", "ru"),
        _pred("2", "quality_problem", "quality_problem", "ru"),
        _pred("3", "wrong_item", "quality_problem", "mixed"),
        _pred("4", "positive", "positive", "mixed"),
    ]
    res = evaluate_predictions(worked, min_group_size=20)
    assert res["accuracy"] == pytest.approx(0.75, abs=1e-6)
    assert res["macro_f1"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert res["confusion_matrix"] == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ]
    # Both ru (2) and mixed (2) are < 20 -> numeric score suppressed, examples provided
    assert res["by_language_group"]["mixed"]["count"] == 2
    assert res["by_language_group"]["mixed"]["score_suppressed"] is True
    assert res["by_language_group"]["mixed"]["macro_f1"] is None
    assert len(res["by_language_group"]["mixed"]["examples"]) == 2

    # 20 kk predictions -> score MUST be quoted
    twenty_kk = [
        _pred(f"k{i}", "positive", "positive", "kk") for i in range(20)
    ] + [
        _pred(f"m{i}", "wrong_item", "positive", "mixed") for i in range(3)
    ]
    res2 = evaluate_predictions(twenty_kk, min_group_size=20)
    assert res2["by_language_group"]["kk"]["score_suppressed"] is False
    assert res2["by_language_group"]["kk"]["macro_f1"] == pytest.approx(1.0, abs=1e-6)
    assert res2["by_language_group"]["mixed"]["score_suppressed"] is True


def test_aggregate_multi_seed_matches_worked_mean_and_std() -> None:
    summary = aggregate_multi_seed([0.70, 0.80, 0.90])
    assert summary["mean"] == pytest.approx(0.80, abs=1e-6)
    assert summary["std"] == pytest.approx(0.10, abs=1e-6)
    assert summary["n"] == 3


def test_predictions_csv_roundtrip_and_end_to_end_experiment_runner(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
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
        ReviewRecord("v1", "Доставка опоздала курьер не приехал", "delivery_problem", "ru", "wb"),
        ReviewRecord("v2", "Товар сломанный качество плохое сразу треснул", "quality_problem", "ru", "wb"),
        ReviewRecord("v3", "Прислали другой размер ошибочный товар", "wrong_item", "ru", "wb"),
        ReviewRecord("v4", "Отличный товар рекомендую спасибо большое", "positive", "ru", "wb"),
    ]
    test = [
        ReviewRecord("te1", "Доставка долгая очень курьер опоздал на два дня", "delivery_problem", "ru", "flip"),
        ReviewRecord("te2", "Товар жақсы но доставка кешігіп келді", "delivery_problem", "mixed", "flip"),
        ReviewRecord("te3", "Сапасы нашар бір күнде сынып қалды", "quality_problem", "kk", "flip"),
        ReviewRecord("te4", "Отличный качественный товар рекомендую всем", "positive", "ru", "flip"),
    ]
    save_reviews_csv(train, data_dir / "train.csv")
    save_reviews_csv(val, data_dir / "val.csv")
    save_reviews_csv(test, data_dir / "test.csv")

    pred_path = tmp_path / "predictions" / "lstm_scratch_seed42.csv"
    hist_path = tmp_path / "experiments" / "history_lstm_scratch_seed42.json"
    log_path = tmp_path / "experiments" / "experiment_log.csv"
    ckpt_dir = tmp_path / "checkpoints" / "lstm_scratch_seed42"

    row = run_single_experiment(
        model_name="lstm_scratch",
        seed=42,
        train_path=data_dir / "train.csv",
        val_path=data_dir / "val.csv",
        test_path=data_dir / "test.csv",
        predictions_path=pred_path,
        history_path=hist_path,
        log_path=log_path,
        checkpoint_dir=ckpt_dir,
        epochs=2,
        batch_size=4,
    )

    assert pred_path.exists()
    assert hist_path.exists()
    assert log_path.exists()
    assert ckpt_dir.exists()

    # Recomputing metrics from saved predictions must match logged numbers exactly
    loaded_preds = load_predictions_csv(pred_path)
    recomputed = evaluate_predictions(loaded_preds)
    assert recomputed["macro_f1"] == pytest.approx(float(row["test_macro_f1"]), abs=1e-6)
    assert recomputed["accuracy"] == pytest.approx(float(row["test_accuracy"]), abs=1e-6)

    # Loss history must contain 2 epochs
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    assert len(hist["train_losses"]) == 2
    assert len(hist["val_losses"]) == 2

    # Experiment log CSV must record required reproducibility fields
    with log_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["model"] == "lstm_scratch"
    assert rows[0]["seed"] == "42"
    assert rows[0]["status"] == "ok"
    assert rows[0]["torch_version"] != ""

    # Predictions CSV save/load round-trip check
    rt_path = tmp_path / "roundtrip.csv"
    save_predictions_csv(loaded_preds, rt_path)
    assert load_predictions_csv(rt_path) == loaded_preds


def test_extract_errors_by_language_and_generate_report_figures_from_saved_files(
    tmp_path: Path,
) -> None:
    reviews = {
        "r1": ReviewRecord("r1", "Тапсырыс кешігіп келді өте ұзақ", "delivery_problem", "kk", "src_kk"),
        "r2": ReviewRecord("r2", "Прислали другой товар вместо заказанного", "wrong_item", "ru", "src_ru"),
        "r3": ReviewRecord("r3", "Товар жақсы но доставка 10 дней", "delivery_problem", "mixed", "src_mx"),
        "r4": ReviewRecord("r4", "Отличный товар рекомендую всем покупателям", "positive", "ru", "src_ru"),
    }
    preds = [
        _pred("r1", "delivery_problem", "positive", "kk"),
        _pred("r2", "wrong_item", "quality_problem", "ru"),
        _pred("r3", "delivery_problem", "positive", "mixed"),
        _pred("r4", "positive", "positive", "ru"),
    ]

    grouped = extract_errors_by_language(preds, reviews)
    assert [e["review_id"] for e in grouped["kk"]] == ["r1"]
    assert [e["review_id"] for e in grouped["ru"]] == ["r2"]
    assert [e["review_id"] for e in grouped["mixed"]] == ["r3"]
    assert grouped["kk"][0]["text"] == reviews["r1"].text
    assert grouped["ru"][0]["predicted_category"] == "quality_problem"

    # Generate loss curve and confusion matrix figures purely from saved files
    histories_dir = tmp_path / "experiments"
    histories_dir.mkdir(parents=True)
    for run_id in (
        "lstm_scratch_seed42",
        "distilbert_finetuned_seed42",
        "distilbert_high_lr_seed42",
    ):
        (histories_dir / f"history_{run_id}.json").write_text(
            json.dumps({"train_losses": [1.3, 0.8], "val_losses": [1.2, 0.9]}),
            encoding="utf-8",
        )

    per_run = {
        "lstm_scratch_seed42": evaluate_predictions(preds),
        "distilbert_finetuned_seed42": evaluate_predictions(preds),
    }
    figures_dir = tmp_path / "figures"
    written = generate_report_figures(per_run, histories_dir, figures_dir)
    expected_names = {"loss_curves.png", "cm_distilbert_seed42.png", "cm_lstm_seed42.png"}
    assert {p.name for p in written} == expected_names
    for png in written:
        assert png.exists() and png.stat().st_size > 1000
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_summarize_multi_seed_computes_per_language_group_mean_and_std_and_suppresses_small_groups() -> None:
    seed42_preds = [
        _pred(f"r{i}", "positive", "positive", "ru") for i in range(20)
    ] + [
        _pred(f"k{i}", "delivery_problem", "delivery_problem" if i < 10 else "positive", "kk")
        for i in range(20)
    ] + [
        _pred(f"m{i}", "quality_problem", "positive", "mixed") for i in range(5)
    ]
    seed123_preds = [
        _pred(f"r{i}", "positive", "positive" if i < 16 else "wrong_item", "ru") for i in range(20)
    ] + [
        _pred(f"k{i}", "delivery_problem", "delivery_problem", "kk") for i in range(20)
    ] + [
        _pred(f"m{i}", "quality_problem", "quality_problem", "mixed") for i in range(5)
    ]
    per_run = {
        "distilbert_finetuned_seed42": evaluate_predictions(seed42_preds, min_group_size=20),
        "distilbert_finetuned_seed123": evaluate_predictions(seed123_preds, min_group_size=20),
    }

    summary = summarize_multi_seed(per_run)
    db = summary["distilbert_finetuned"]
    assert db["macro_f1"]["n"] == 2
    assert db["by_language_group"]["ru"]["count"] == 20
    assert db["by_language_group"]["ru"]["score_suppressed"] is False
    assert db["by_language_group"]["ru"]["macro_f1"]["n"] == 2
    assert db["by_language_group"]["kk"]["score_suppressed"] is False
    assert db["by_language_group"]["kk"]["macro_f1"]["n"] == 2
    assert db["by_language_group"]["mixed"]["count"] == 5
    assert db["by_language_group"]["mixed"]["score_suppressed"] is True
    assert db["by_language_group"]["mixed"]["macro_f1"] is None
