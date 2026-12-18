# CSCI1409 Final Project (Option C) — Kazakh & Russian Product Review Classification

**Research Question:** Does a fine-tuned pretrained multilingual Transformer (`distilbert-base-multilingual-cased`) classify real Kazakh, Russian, and mixed-language product reviews better than an LSTM trained from scratch?

---

## 1. Labeling Rules (Defined Before Labeling)

### Categories (4 Mutually Exclusive Classes)

| Category | Definition |
| --- | --- |
| `delivery_problem` | Late or lost shipment, courier/pickup-point issue, poor or damaged shipping packaging, or cancellation during delivery. |
| `quality_problem` | Defective, broken, poor material/craftsmanship, stopped working early, or does not work as advertised. |
| `wrong_item` | Wrong size, color, model, or quantity sent; missing parts/accessories; or item does not match the ordered product. |
| `positive` | Overall satisfied customer who praises or recommends the product with no actionable complaint. |

### Tie-Break Hierarchy (Multi-Issue Reviews)

Every review receives **exactly one** category. When a review mentions more than one issue, apply this strict priority order:

`wrong_item` > `quality_problem` > `delivery_problem` > `positive`

- *Rationale*: Receiving the wrong or incomplete item is the most concrete fulfillment error; a defective product overrides a slow delivery; any concrete complaint overrides positive politeness ("thank you, but...").

### Language Group Rules

| Language Group | Definition |
| --- | --- |
| `kk` | Predominantly Kazakh text (including informal Cyrillic without Kazakh diacritics such as `"кушти тауар"` or Latin Kazakh such as `"keremet"`), allowing at most one borrowed Russian noun (e.g., `"товар"`, `"доставка"`). |
| `ru` | Entirely Russian text. |
| `mixed` | Meaningful phrases/clauses or at least two distinct content words from **both** Kazakh and Russian. |

### Minimum Length Filter & Privacy Rules

- **Minimum length** (applied identically to train, validation, and test): **≥ 4 words AND ≥ 20 characters** after trimming whitespace and emojis.
- **Privacy**: All personal names, usernames, phone numbers, email addresses, street addresses, and order numbers are stripped before committing any data.

### Labeled Examples (Including Unclear / Multi-Issue Cases)

| Review Text | Category | Language Group | Rule Applied |
| --- | --- | --- | --- |
| «Заказывал черный цвет 42 размер, прислали синий 40, еще и коробка мятая.» | `wrong_item` | `ru` | Mentions wrong item + damaged box → `wrong_item` wins by Tie-Break Hierarchy. |
| «Тапсырыс бір апта кешігіп келді, бірақ сапасы мүлде нашар, бір күнде сынып қалды.» | `quality_problem` | `kk` | Mentions late delivery + broke in one day → `quality_problem` beats `delivery_problem`. |
| «Товар өте жақсы, но доставка 10 күнге созылып кетті, курьер звондамады.» | `delivery_problem` | `mixed` | Positive product note + concrete delivery failure → `delivery_problem` beats `positive`; KZ+RU clauses → `mixed`. |
| «Рахмет, тауар уақытылы келді, сапасы керемет, бәрі ұнады!» | `positive` | `kk` | Fully satisfied with no actionable complaint → `positive`. |
| «Кушти товар, быстро привезли, сапасы огонь, рекомендую всем!» | `positive` | `mixed` | Both KZ and RU content words (`кушти`, `сапасы`, `быстро привезли`, `рекомендую`) → `mixed`; no complaint → `positive`. |

---

## 2. Data Sources & Zero-Leakage Protocol

- **Frozen Test Set (`data/test.csv`)**: **120 real product & shopping reviews** (30 per category; **44 `kk`, 60 `ru`, 16 `mixed`** — per Option C rules, since `mixed` has fewer than 20 reviews, its examples are analyzed qualitatively rather than quoting a noisy score). Collected freshly (May 2024 – December 2026) from 22 public Kazakhstani e-commerce sources disjoint from the training pool (`flip.kz` public product pages plus Apple App Store KZ & Google Play KZ reviews for Temu, Ozon, Flip, Technodom, Sulpak, Arbuz.kz, Lamoda, AliExpress, Joom, Gold Apple, Magnum Go, Pinduoduo, Evrika, Alibaba, and Shein; `robots.txt` checked and every source cited in `data/test.csv`). Committed and pushed to GitHub **before any model training begins** and never modified afterward. Original pre-labeling records are preserved locally outside this public repository for defense inspection.
- **Training Pool (`data/train.csv`, `data/val.csv`)**: **995 unique real reviews** (**795 train / 200 validation**, group-aware stratified by `category × language_group`, after removing 5 intra-pool duplicates from 1,000 mined candidates; `dropped_test_overlap = 0` logged in `data/split_audit.json`) sourced strictly from platforms disjoint from the test set:
  1. **KazSAnDRA** (`IS2AI/KazSAnDRA`, `market` domain filtered strictly to `kas` / Kaspi.kz rows — excluding `fli` rows completely; Yeshpanov & Varol, 2024, `arXiv:2403.19335`) for Kazakh and Kazakh-Russian code-switched reviews.
  2. **Wildberries Feedbacks** (`nyuuzyou/wb-feedbacks`, CC0-1.0) for Russian e-commerce product reviews.
- **Anti-Leakage Checks**:
  1. Exact and normalized/fuzzy deduplication within the training pool and against `data/test.csv`.
  2. Group-aware splitting wherever author/product identifiers exist.
  3. LSTM vocabulary built strictly on `data/train.csv` only.
  4. All checkpoint and hyperparameter selections made strictly on validation macro-F1; `data/test.csv` evaluated once per finished run.

---

## 3. Reproducibility & Commands

### Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Run Automated Tests

```bash
pytest
```

### Train Models (8-Run Experiment Matrix)

You can run the full 8-run matrix either via the **Google Colab GPU notebook wrapper** (`train_colab.ipynb`) or directly via the exact CLI commands below:

```bash
# Baseline: 1-layer PyTorch LSTM from scratch (3 seeds)
python -m review_classifier.run_experiment --model lstm_scratch --seed 42
python -m review_classifier.run_experiment --model lstm_scratch --seed 123
python -m review_classifier.run_experiment --model lstm_scratch --seed 777

# Main model: Fine-tuned distilbert-base-multilingual-cased (3 seeds)
python -m review_classifier.run_experiment --model distilbert_finetuned --seed 42
python -m review_classifier.run_experiment --model distilbert_finetuned --seed 123
python -m review_classifier.run_experiment --model distilbert_finetuned --seed 777

# Required tested choice: Frozen DistilBERT encoder (1 seed)
python -m review_classifier.run_experiment --model distilbert_frozen --seed 42

# Planned negative result: Overly high learning rate (5e-4, 1 seed)
python -m review_classifier.run_experiment --model distilbert_high_lr --seed 42
```

### Recompute Every Reported Metric & Figure From Saved Predictions (No Model Required)

```bash
python -m review_classifier.evaluate \
  --predictions-dir predictions \
  --test-csv data/test.csv \
  --output-dir reports/metrics \
  --histories-dir experiments \
  --figures-dir reports/figures
```

### Trained Weights & One-Cell Local CPU Inference Demo

- **Trained weights (GitHub Release `v1.0-weights`)**: [https://github.com/InayatRasul/kz-ru-review-classifier/releases/tag/v1.0-weights](https://github.com/InayatRasul/kz-ru-review-classifier/releases/tag/v1.0-weights)
  - Contains `checkpoints/distilbert_finetuned_seed42` (`best_val_macro_f1 = 0.8639`) and `checkpoints/lstm_scratch_seed42` (`best_val_macro_f1 = 0.7152`).
  - Download & extract into the repository root:
    ```bash
    curl -L -o best_weights.tar.gz \
      https://github.com/InayatRasul/kz-ru-review-classifier/releases/download/v1.0-weights/best_weights.tar.gz
    tar -xzf best_weights.tar.gz
    ```
- **One-cell demo**: Open `demo_inference.ipynb` (loads `checkpoints/distilbert_finetuned_seed42` once on CPU and classifies Kazakh, Russian, and mixed reviews in ~2 seconds, well under 1 minute) or run via CLI:
  ```bash
  python -m review_classifier.infer \
    --checkpoint checkpoints/distilbert_finetuned_seed42 \
    --text "Товар өте жақсы, но доставка бір аптаға кешігіп келді, курьер звондамады."
  ```

---

## 4. Verified Results Summary (Frozen Test Set, n = 120)

All 8 training runs executed on Google Colab GPU (`Tesla T4`, `Python 3.13.18`, `torch 2.14.1+cu130`, `transformers 5.24.1`; exact per-run metadata and commands in `experiments/experiment_log.csv`). Local CPU inference and automated tests run on `Python 3.12.16` with pinned `requirements.txt` (`torch==2.6.0`, `transformers==4.49.0`). Every metric below is recomputed solely from `predictions/*.csv` via `python -m review_classifier.evaluate`.

| Model Configuration | Seeds | Val Macro-F1 | Test Accuracy | Test Macro-F1 (Main Metric) |
| --- | --- | --- | --- | --- |
| `lstm_scratch` (baseline) | 42, 123, 777 | 0.6485 ± 0.0589 | 0.5028 ± 0.0809 | **0.4696 ± 0.0998** |
| `distilbert_finetuned` (main) | 42, 123, 777 | 0.8594 ± 0.0047 | 0.6000 ± 0.0083 | **0.5894 ± 0.0156** |
| `distilbert_frozen` (ablation) | 42 | 0.4787 | 0.4833 | **0.4831** |
| `distilbert_high_lr` (`lr=5e-4`, negative result) | 42 | 0.1016 | 0.2500 | **0.1000** |

### Per-Language Group Test Macro-F1 (3-Seed Mean ± Std)

| Language Group | Test Count (`n`) | `lstm_scratch` | `distilbert_finetuned` |
| --- | --- | --- | --- |
| `ru` (Russian) | 60 | 0.4414 ± 0.1493 | **0.6900 ± 0.0323** |
| `kk` (Kazakh) | 44 | 0.4622 ± 0.0712 | **0.4970 ± 0.0282** |
| `mixed` (KZ+RU) | 16 (`< 20`) | *Score suppressed — qualitative analysis* | *Score suppressed — qualitative analysis* |

### Deliverables in Repository

- **Report (2-page PDF)**: `reports/CSCI1409_Report.pdf`
- **Defense Slides (5 slides)**: `reports/CSCI1409_Defense_Slides.pdf`
- **Experiment Log & Loss Histories**: `experiments/experiment_log.csv`, `experiments/history_*.json`
- **Saved Test Predictions**: `predictions/*.csv` (all 8 runs)
- **Recomputed Metrics, Error JSONs & Figures**: `reports/metrics/recomputed_metrics.json`, `reports/metrics/errors_*.json`, `reports/figures/`
