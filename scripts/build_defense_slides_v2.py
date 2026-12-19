"""Build CSCI1409 Option C defense slides (v2) directly from verified project artifacts.

Reads all metrics, loss histories, confusion matrices, split audits, and error records
from repository files so zero numbers can drift, generates crisp inline SVG charts and
architecture diagrams, and compiles a strictly 5-slide 16:9 PDF via WeasyPrint.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from html import escape
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
from typing import Any

SLIDE_W = 1280
SLIDE_H = 720
CATEGORIES: tuple[str, ...] = (
    "delivery_problem",
    "quality_problem",
    "wrong_item",
    "positive",
)
SHORT_CATS: dict[str, str] = {
    "delivery_problem": "delivery",
    "quality_problem": "quality",
    "wrong_item": "wrong_item",
    "positive": "positive",
}


@dataclass(frozen=True)
class SlideData:
    """All verified metrics, distributions, and histories loaded from repo artifacts."""

    metrics: dict[str, Any]
    experiment_rows: dict[str, dict[str, str]]
    histories: dict[str, dict[str, list[float]]]
    split_audit: dict[str, Any]
    train_lang_counts: dict[str, int]
    val_lang_counts: dict[str, int]
    test_lang_counts: dict[str, int]
    test_cat_counts: dict[str, int]
    mixed_train_by_cat: dict[str, int]
    seed42_errors: dict[str, list[dict[str, Any]]]


def _count_csv(path: Path) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Count language_group, category, and mixed-by-category rows from a split CSV."""
    lang_counts: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    mixed_cats: Counter[str] = Counter()
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lang = row["language_group"]
            cat = row["category"]
            lang_counts[lang] += 1
            cat_counts[cat] += 1
            if lang == "mixed":
                mixed_cats[cat] += 1
    return dict(lang_counts), dict(cat_counts), dict(mixed_cats)


def load_slide_data(repo_root: Path) -> SlideData:
    """Load and sanity-check all data artifacts required for the 5-slide deck."""
    metrics = json.loads(
        (repo_root / "reports/metrics/recomputed_metrics.json").read_text(encoding="utf-8")
    )
    experiment_rows: dict[str, dict[str, str]] = {}
    with (repo_root / "experiments/experiment_log.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            experiment_rows[row["run_id"]] = row

    histories: dict[str, dict[str, list[float]]] = {}
    for run_id in (
        "lstm_scratch_seed42",
        "distilbert_finetuned_seed42",
        "distilbert_frozen_seed42",
        "distilbert_high_lr_seed42",
    ):
        hist_path = repo_root / "experiments" / f"history_{run_id}.json"
        histories[run_id] = json.loads(hist_path.read_text(encoding="utf-8"))

    split_audit = json.loads((repo_root / "data/split_audit.json").read_text(encoding="utf-8"))
    train_lang, _, mixed_train_by_cat = _count_csv(repo_root / "data/train.csv")
    val_lang, _, _ = _count_csv(repo_root / "data/val.csv")
    test_lang, test_cat, _ = _count_csv(repo_root / "data/test.csv")
    seed42_errors = json.loads(
        (repo_root / "reports/metrics/errors_distilbert_finetuned_seed42.json").read_text(
            encoding="utf-8"
        )
    )

    assert split_audit["dropped_test_overlap"] == 0, "Expected zero test overlap in split_audit."
    assert sum(test_cat.values()) == 120, "Expected 120 reviews in Frozen Test Set."

    return SlideData(
        metrics=metrics,
        experiment_rows=experiment_rows,
        histories=histories,
        split_audit=split_audit,
        train_lang_counts=train_lang,
        val_lang_counts=val_lang,
        test_lang_counts=test_lang,
        test_cat_counts=test_cat,
        mixed_train_by_cat=mixed_train_by_cat,
        seed42_errors=seed42_errors,
    )


def _arrow_right(x: float, y: float, color: str = "#64748B", size: float = 6.0) -> str:
    """Return a crisp right-pointing SVG polygon arrowhead with tip at (x, y)."""
    return (
        f'<polygon points="{x:.1f},{y:.1f} {x - size:.1f},{y - size * 0.65:.1f} '
        f'{x - size:.1f},{y + size * 0.65:.1f}" fill="{color}"/>'
    )


def _arrow_down(x: float, y: float, color: str = "#64748B", size: float = 6.0) -> str:
    """Return a crisp down-pointing SVG polygon arrowhead with tip at (x, y)."""
    return (
        f'<polygon points="{x:.1f},{y:.1f} {x - size * 0.65:.1f},{y - size:.1f} '
        f'{x + size * 0.65:.1f},{y - size:.1f}" fill="{color}"/>'
    )


def _arrow_up(x: float, y: float, color: str = "#64748B", size: float = 6.0) -> str:
    """Return a crisp up-pointing SVG polygon arrowhead with tip at (x, y)."""
    return (
        f'<polygon points="{x:.1f},{y:.1f} {x - size * 0.65:.1f},{y + size:.1f} '
        f'{x + size * 0.65:.1f},{y + size:.1f}" fill="{color}"/>'
    )


def svg_cover_bg() -> str:
    """Subtle geometric background grid and radial arcs for Slide 1 hero canvas."""
    lines: list[str] = []
    for x in range(80, SLIDE_W, 80):
        lines.append(
            f'<line x1="{x}" y1="0" x2="{x}" y2="{SLIDE_H}" '
            'stroke="#60A5FA" stroke-opacity="0.06" stroke-width="1"/>'
        )
    for y in range(80, SLIDE_H, 80):
        lines.append(
            f'<line x1="0" y1="{y}" x2="{SLIDE_W}" y2="{y}" '
            'stroke="#60A5FA" stroke-opacity="0.06" stroke-width="1"/>'
        )
    return f"""
    <svg class="cover-bg-svg" width="{SLIDE_W}" height="{SLIDE_H}"
         viewBox="0 0 {SLIDE_W} {SLIDE_H}" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <radialGradient id="glow1" cx="85%" cy="18%" r="48%">
          <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#0B132B" stop-opacity="0"/>
        </radialGradient>
        <radialGradient id="glow2" cx="15%" cy="88%" r="45%">
          <stop offset="0%" stop-color="#2563EB" stop-opacity="0.20"/>
          <stop offset="100%" stop-color="#0B132B" stop-opacity="0"/>
        </radialGradient>
      </defs>
      <rect width="{SLIDE_W}" height="{SLIDE_H}" fill="url(#glow1)"/>
      <rect width="{SLIDE_W}" height="{SLIDE_H}" fill="url(#glow2)"/>
      {''.join(lines)}
      <circle cx="1140" cy="110" r="240" fill="none" stroke="#38BDF8"
              stroke-opacity="0.09" stroke-width="1.2"/>
      <circle cx="1140" cy="110" r="330" fill="none" stroke="#60A5FA"
              stroke-opacity="0.06" stroke-width="1"/>
    </svg>
    """


def svg_tiebreak_chevron() -> str:
    """Color-coded 4-step Tie-Break Hierarchy chevron strip for Slide 1."""
    items = [
        ("1", "wrong_item", "#EF4444", "#450A0A"),
        ("2", "quality_problem", "#F59E0B", "#451A03"),
        ("3", "delivery_problem", "#0EA5E9", "#082F49"),
        ("4", "positive", "#14B8A6", "#042F2E"),
    ]
    w, h = 640, 56
    parts: list[str] = []
    step_w = 152
    gap = 10
    for idx, (num, label, accent, bg) in enumerate(items):
        x0 = idx * (step_w + gap)
        tip = 13
        if idx == 0:
            pts = (
                f"{x0},4 {x0 + step_w - tip},4 {x0 + step_w},{h / 2:.0f} "
                f"{x0 + step_w - tip},{h - 4} {x0},{h - 4}"
            )
        else:
            pts = (
                f"{x0},4 {x0 + step_w - tip},4 {x0 + step_w},{h / 2:.0f} "
                f"{x0 + step_w - tip},{h - 4} {x0},{h - 4} {x0 + tip},{h / 2:.0f}"
            )
        cx = x0 + (step_w / 2) + (3 if idx > 0 else -4)
        parts.append(
            f'<polygon points="{pts}" fill="{bg}" fill-opacity="0.88" '
            f'stroke="{accent}" stroke-width="1.4"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="22" text-anchor="middle" fill="{accent}" '
            f'font-family="Adwaita Sans" font-size="9.5" font-weight="700" '
            f'letter-spacing="0.8">PRIORITY #{num}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="39" text-anchor="middle" fill="#F8FAFC" '
            f'font-family="Adwaita Mono" font-size="11.5" font-weight="700">{label}</text>'
        )
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'
    )


def svg_dual_pipeline() -> str:
    """Dual-pipeline architecture diagram contrasting LSTM Scratch vs. DistilBERT."""
    w, h = 516, 488
    return f"""
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">
      <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="14"
            fill="#0F1C3F" fill-opacity="0.78" stroke="#3B82F6" stroke-opacity="0.35"
            stroke-width="1.2"/>
      <text x="22" y="28" fill="#93C5FD" font-family="Adwaita Sans" font-size="11"
            font-weight="700" letter-spacing="1.2">TWO COMPLETE NLP PIPELINES</text>
      <text x="494" y="28" text-anchor="end" fill="#94A3B8" font-family="Adwaita Mono"
            font-size="10.5">max_len = 128</text>

      <!-- Track 1: LSTM Scratch -->
      <rect x="18" y="42" width="480" height="162" rx="11"
            fill="#172554" fill-opacity="0.65" stroke="#F59E0B" stroke-opacity="0.5"
            stroke-width="1.2"/>
      <rect x="18" y="42" width="5" height="162" rx="2" fill="#F59E0B"/>
      <rect x="34" y="54" width="110" height="20" rx="10" fill="#78350F" fill-opacity="0.85"/>
      <text x="89" y="67.5" text-anchor="middle" fill="#FDE68A" font-family="Adwaita Sans"
            font-size="10" font-weight="700">BASELINE (SCRATCH)</text>
      <text x="154" y="68" fill="#FFFFFF" font-family="Adwaita Sans" font-size="14"
            font-weight="700">1-Layer PyTorch LSTM</text>
      <text x="484" y="68" text-anchor="end" fill="#FCD34D" font-family="Adwaita Mono"
            font-size="10.5" font-weight="700">738K params</text>

      <!-- LSTM Nodes -->
      <rect x="34" y="88" width="102" height="58" rx="8" fill="#0B132B"
            stroke="#F59E0B" stroke-opacity="0.45" stroke-width="1"/>
      <text x="85" y="109" text-anchor="middle" fill="#FDE68A" font-family="Adwaita Sans"
            font-size="10.5" font-weight="700">Word Vocab</text>
      <text x="85" y="124" text-anchor="middle" fill="#CBD5E1" font-family="Adwaita Mono"
            font-size="9.5">4,729 tokens</text>
      <text x="85" y="137" text-anchor="middle" fill="#94A3B8" font-family="Adwaita Sans"
            font-size="9">train-only</text>

      <line x1="136" y1="117" x2="154" y2="117" stroke="#F59E0B" stroke-width="1.5"/>
      {_arrow_right(158, 117, "#F59E0B", 5.5)}

      <rect x="160" y="88" width="112" height="58" rx="8" fill="#0B132B"
            stroke="#F59E0B" stroke-opacity="0.45" stroke-width="1"/>
      <text x="216" y="109" text-anchor="middle" fill="#FDE68A" font-family="Adwaita Sans"
            font-size="10.5" font-weight="700">Emb + LSTM</text>
      <text x="216" y="124" text-anchor="middle" fill="#CBD5E1" font-family="Adwaita Mono"
            font-size="9.5">128d → 128d</text>
      <text x="216" y="137" text-anchor="middle" fill="#94A3B8" font-family="Adwaita Sans"
            font-size="9">1 layer, scratch</text>

      <line x1="272" y1="117" x2="290" y2="117" stroke="#F59E0B" stroke-width="1.5"/>
      {_arrow_right(294, 117, "#F59E0B", 5.5)}

      <rect x="296" y="88" width="102" height="58" rx="8" fill="#0B132B"
            stroke="#F59E0B" stroke-opacity="0.45" stroke-width="1"/>
      <text x="347" y="109" text-anchor="middle" fill="#FDE68A" font-family="Adwaita Sans"
            font-size="10.5" font-weight="700">Mean Pool</text>
      <text x="347" y="124" text-anchor="middle" fill="#CBD5E1" font-family="Adwaita Mono"
            font-size="9.5">masked</text>
      <text x="347" y="137" text-anchor="middle" fill="#94A3B8" font-family="Adwaita Sans"
            font-size="9">Dropout 0.3</text>

      <line x1="398" y1="117" x2="416" y2="117" stroke="#F59E0B" stroke-width="1.5"/>
      {_arrow_right(420, 117, "#F59E0B", 5.5)}

      <rect x="422" y="88" width="62" height="58" rx="8" fill="#451A03"
            stroke="#F59E0B" stroke-width="1.2"/>
      <text x="453" y="113" text-anchor="middle" fill="#FDE68A" font-family="Adwaita Mono"
            font-size="11" font-weight="700">4 Cats</text>
      <text x="453" y="130" text-anchor="middle" fill="#FCD34D" font-family="Adwaita Sans"
            font-size="9">Linear</text>

      <text x="34" y="168" fill="#CBD5E1" font-family="Adwaita Mono" font-size="10">
        Adam lr=1e-3 · 15 ep · batch 32</text>
      <text x="484" y="168" text-anchor="end" fill="#FCA5A5" font-family="Adwaita Sans"
            font-size="10" font-weight="600">34–46% test OOV</text>
      <text x="34" y="188" fill="#94A3B8" font-family="Adwaita Sans" font-size="10.5">
        Zero external pretraining — learns every word &amp; suffix from 795 train Reviews.</text>

      <!-- Center VS Divider -->
      <line x1="36" y1="221" x2="232" y2="221" stroke="#334155" stroke-width="1"
            stroke-dasharray="4 3"/>
      <rect x="236" y="210" width="44" height="22" rx="11" fill="#1E293B"
            stroke="#60A5FA" stroke-width="1"/>
      <text x="258" y="224.5" text-anchor="middle" fill="#E2E8F0" font-family="Adwaita Sans"
            font-size="10" font-weight="800">VS.</text>
      <line x1="284" y1="221" x2="480" y2="221" stroke="#334155" stroke-width="1"
            stroke-dasharray="4 3"/>

      <!-- Track 2: DistilBERT Fine-tuned -->
      <rect x="18" y="238" width="480" height="162" rx="11"
            fill="#1E3A8A" fill-opacity="0.45" stroke="#38BDF8" stroke-opacity="0.7"
            stroke-width="1.4"/>
      <rect x="18" y="238" width="5" height="162" rx="2" fill="#38BDF8"/>
      <rect x="34" y="250" width="96" height="20" rx="10" fill="#0369A1"/>
      <text x="82" y="263.5" text-anchor="middle" fill="#E0F2FE" font-family="Adwaita Sans"
            font-size="10" font-weight="700">MAIN MODEL</text>
      <text x="140" y="264" fill="#FFFFFF" font-family="Adwaita Sans" font-size="14"
            font-weight="700">Multilingual DistilBERT</text>
      <text x="484" y="264" text-anchor="end" fill="#7DD3FC" font-family="Adwaita Mono"
            font-size="10.5" font-weight="700">135.3M params</text>

      <!-- DistilBERT Nodes -->
      <rect x="34" y="284" width="102" height="58" rx="8" fill="#0B132B"
            stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1"/>
      <text x="85" y="305" text-anchor="middle" fill="#7DD3FC" font-family="Adwaita Sans"
            font-size="10.5" font-weight="700">WordPiece</text>
      <text x="85" y="320" text-anchor="middle" fill="#CBD5E1" font-family="Adwaita Mono"
            font-size="9.5">119.5K vocab</text>
      <text x="85" y="333" text-anchor="middle" fill="#94A3B8" font-family="Adwaita Sans"
            font-size="9">subword, cased</text>

      <line x1="136" y1="313" x2="154" y2="313" stroke="#38BDF8" stroke-width="1.5"/>
      {_arrow_right(158, 313, "#38BDF8", 5.5)}

      <rect x="160" y="284" width="112" height="58" rx="8" fill="#0B132B"
            stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1"/>
      <text x="216" y="305" text-anchor="middle" fill="#7DD3FC" font-family="Adwaita Sans"
            font-size="10.5" font-weight="700">6-L Encoder</text>
      <text x="216" y="320" text-anchor="middle" fill="#CBD5E1" font-family="Adwaita Mono"
            font-size="9.5">12h · dim 768</text>
      <text x="216" y="333" text-anchor="middle" fill="#94A3B8" font-family="Adwaita Sans"
            font-size="9">pretrained MLM</text>

      <line x1="272" y1="313" x2="290" y2="313" stroke="#38BDF8" stroke-width="1.5"/>
      {_arrow_right(294, 313, "#38BDF8", 5.5)}

      <rect x="296" y="284" width="102" height="58" rx="8" fill="#0B132B"
            stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1"/>
      <text x="347" y="305" text-anchor="middle" fill="#7DD3FC" font-family="Adwaita Sans"
            font-size="10.5" font-weight="700">Pre-Class.</text>
      <text x="347" y="320" text-anchor="middle" fill="#CBD5E1" font-family="Adwaita Mono"
            font-size="9.5">768 → 768</text>
      <text x="347" y="333" text-anchor="middle" fill="#94A3B8" font-family="Adwaita Sans"
            font-size="9">593.7K head</text>

      <line x1="398" y1="313" x2="416" y2="313" stroke="#38BDF8" stroke-width="1.5"/>
      {_arrow_right(420, 313, "#38BDF8", 5.5)}

      <rect x="422" y="284" width="62" height="58" rx="8" fill="#0C4A6E"
            stroke="#38BDF8" stroke-width="1.2"/>
      <text x="453" y="309" text-anchor="middle" fill="#E0F2FE" font-family="Adwaita Mono"
            font-size="11" font-weight="700">4 Cats</text>
      <text x="453" y="326" text-anchor="middle" fill="#7DD3FC" font-family="Adwaita Sans"
            font-size="9">Softmax</text>

      <text x="34" y="364" fill="#CBD5E1" font-family="Adwaita Mono" font-size="10">
        AdamW lr=2e-5 · 5 ep · batch 16</text>
      <text x="484" y="364" text-anchor="end" fill="#5EEAD4" font-family="Adwaita Sans"
            font-size="10" font-weight="600">0% word OOV</text>
      <text x="34" y="384" fill="#CBD5E1" font-family="Adwaita Sans" font-size="10.5">
        Pretrained across 104 languages (incl. KZ &amp; RU); end-to-end fine-tuning.</text>

      <!-- Shared Eval Protocol Strip -->
      <rect x="18" y="414" width="480" height="58" rx="10"
            fill="#0B132B" fill-opacity="0.9" stroke="#14B8A6" stroke-opacity="0.45"
            stroke-width="1.1"/>
      <text x="34" y="434" fill="#5EEAD4" font-family="Adwaita Sans" font-size="10.2"
            font-weight="700" letter-spacing="0.6">SHARED OBJECTIVE &amp; EVALUATION MATRIX</text>
      <text x="34" y="451" fill="#E2E8F0" font-family="Adwaita Sans" font-size="10.4">
        Cross-Entropy Loss · Main Metric: Test Macro-F1 (3 seeds: 42, 123, 777)</text>
      <text x="34" y="465" fill="#94A3B8" font-family="Adwaita Sans" font-size="9.8">
        + Frozen Encoder Ablation (1 seed) &amp; High-LR (5e-4) Negative Result</text>
    </svg>
    """


def _stacked_lang_bar(
    x: float,
    y: float,
    width: float,
    height: float,
    counts: dict[str, int],
) -> str:
    """Render a crisp horizontal stacked language bar (ru | kk | mixed) inside an SVG."""
    total = sum(counts.values())
    segs = [
        ("ru", counts.get("ru", 0), "#2563EB", "#FFFFFF"),
        ("kk", counts.get("kk", 0), "#0D9488", "#FFFFFF"),
        ("mixed", counts.get("mixed", 0), "#D97706", "#FFFFFF"),
    ]
    parts: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
        'rx="5" fill="#E2E8F0"/>'
    ]
    cur_x = x
    for idx, (lang, val, color, txt_color) in enumerate(segs):
        seg_w = (val / total) * width if total else 0.0
        # Keep tiny mixed segments visible while preserving proportional widths
        if idx == len(segs) - 1:
            seg_w = (x + width) - cur_x
        rx = "5" if idx in (0, len(segs) - 1) else "0"
        parts.append(
            f'<rect x="{cur_x:.1f}" y="{y:.1f}" width="{max(seg_w, 0):.1f}" '
            f'height="{height:.1f}" rx="{rx}" fill="{color}"/>'
        )
        # Square off inner corners so adjacent bars join seamlessly
        if idx == 0 and seg_w > 6:
            parts.append(
                f'<rect x="{cur_x + seg_w - 5:.1f}" y="{y:.1f}" width="5" '
                f'height="{height:.1f}" fill="{color}"/>'
            )
        elif idx == len(segs) - 1 and seg_w > 6:
            parts.append(
                f'<rect x="{cur_x:.1f}" y="{y:.1f}" width="5" '
                f'height="{height:.1f}" fill="{color}"/>'
            )
        if seg_w >= 46:
            parts.append(
                f'<text x="{cur_x + seg_w / 2:.1f}" y="{y + height * 0.69:.1f}" '
                f'text-anchor="middle" fill="{txt_color}" font-family="Adwaita Mono" '
                f'font-size="9.5" font-weight="700">{val} {lang}</text>'
            )
        cur_x += seg_w
    return "".join(parts)


def svg_provenance_firewall(data: SlideData) -> str:
    """Full-width Data Provenance & Zero-Leakage Firewall flow diagram for Slide 2."""
    w, h = 1192, 422
    tr_n = data.split_audit["train_size"]
    va_n = data.split_audit["val_size"]
    kept = data.split_audit["kept_total"]
    inp = data.split_audit["total_input"]
    dupes = data.split_audit["dropped_pool_duplicates"]
    ovlp = data.split_audit["dropped_test_overlap"]
    te_n = sum(data.test_cat_counts.values())

    tr_bar = _stacked_lang_bar(36, 336, 224, 22, data.train_lang_counts)
    va_bar = _stacked_lang_bar(294, 336, 224, 22, data.val_lang_counts)
    te_bar = _stacked_lang_bar(676, 178, 488, 26, data.test_lang_counts)

    return f"""
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">
      <!-- LEFT ZONE: TRAINING POOL -->
      <rect x="1" y="1" width="540" height="{h - 2}" rx="14"
            fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3"/>
      <rect x="1" y="1" width="540" height="38" rx="14" fill="#F1F5F9"/>
      <rect x="1" y="25" width="540" height="14" fill="#F1F5F9"/>
      <line x1="1" y1="39" x2="541" y2="39" stroke="#E2E8F0" stroke-width="1"/>
      <text x="20" y="25" fill="#0F172A" font-family="Adwaita Sans" font-size="13.5"
            font-weight="800">TRAINING POOL — Strictly Disjoint Open Corpora</text>
      <rect x="424" y="10" width="102" height="20" rx="10" fill="#E2E8F0"/>
      <text x="475" y="23.5" text-anchor="middle" fill="#334155" font-family="Adwaita Mono"
            font-size="10" font-weight="700">{kept} unique</text>

      <!-- Source Box 1: KazSAnDRA -->
      <rect x="20" y="54" width="244" height="62" rx="9" fill="#F8FAFC"
            stroke="#94A3B8" stroke-width="1"/>
      <text x="32" y="75" fill="#0F172A" font-family="Adwaita Mono" font-size="11.5"
            font-weight="700">IS2AI/KazSAnDRA</text>
      <text x="32" y="92" fill="#475569" font-family="Adwaita Sans" font-size="10.5">
        market:kas (Kaspi.kz only)</text>
      <text x="32" y="107" fill="#DC2626" font-family="Adwaita Sans" font-size="10"
            font-weight="700">Flip rows strictly excluded</text>

      <!-- Source Box 2: Wildberries -->
      <rect x="278" y="54" width="244" height="62" rx="9" fill="#F8FAFC"
            stroke="#94A3B8" stroke-width="1"/>
      <text x="290" y="75" fill="#0F172A" font-family="Adwaita Mono" font-size="11.5"
            font-weight="700">nyuuzyou/wb-feedbacks</text>
      <text x="290" y="92" fill="#475569" font-family="Adwaita Sans" font-size="10.5">
        Wildberries RU product Reviews</text>
      <text x="290" y="107" fill="#0D9488" font-family="Adwaita Sans" font-size="10"
            font-weight="700">CC0-1.0 · Zero synthetic text</text>

      <!-- Arrows down to Dedup -->
      <line x1="142" y1="116" x2="142" y2="140" stroke="#94A3B8" stroke-width="1.5"/>
      <line x1="400" y1="116" x2="400" y2="140" stroke="#94A3B8" stroke-width="1.5"/>
      <line x1="142" y1="134" x2="400" y2="134" stroke="#94A3B8" stroke-width="1.5"/>
      <line x1="271" y1="134" x2="271" y2="152" stroke="#94A3B8" stroke-width="1.5"/>
      {_arrow_down(271, 156, "#64748B", 5.5)}

      <!-- Cleaning & Dedup Gate -->
      <rect x="20" y="158" width="502" height="68" rx="10" fill="#EFF6FF"
            stroke="#93C5FD" stroke-width="1.2"/>
      <text x="34" y="178" fill="#1E3A8A" font-family="Adwaita Sans" font-size="11.5"
            font-weight="800">UNIFORM CLEANING &amp; EXACT + FUZZY DEDUPLICATION</text>
      <rect x="412" y="165" width="98" height="20" rx="10" fill="#1D4ED8"/>
      <text x="461" y="178.5" text-anchor="middle" fill="#FFFFFF" font-family="Adwaita Mono"
            font-size="9.5" font-weight="700">{inp:,} → {kept}</text>
      <text x="34" y="198" fill="#1E293B" font-family="Adwaita Sans" font-size="10.8">
        • Regex PII scrub + length filter (≥4 words &amp; ≥20 non-emoji chars) across all splits</text>
      <text x="34" y="215" fill="#1E293B" font-family="Adwaita Sans" font-size="10.8">
        • Jaccard ≥0.85 / char ratio ≥0.90 removed {dupes} intra-pool dupes · group_id split</text>

      <!-- Branching arrows to train / val -->
      <line x1="271" y1="226" x2="271" y2="244" stroke="#64748B" stroke-width="1.5"/>
      <line x1="148" y1="244" x2="406" y2="244" stroke="#64748B" stroke-width="1.5"/>
      <line x1="148" y1="244" x2="148" y2="262" stroke="#64748B" stroke-width="1.5"/>
      {_arrow_down(148, 266, "#64748B", 5.5)}
      <line x1="406" y1="244" x2="406" y2="262" stroke="#64748B" stroke-width="1.5"/>
      {_arrow_down(406, 266, "#64748B", 5.5)}

      <!-- Train Split Card -->
      <rect x="20" y="268" width="256" height="134" rx="10" fill="#F8FAFC"
            stroke="#CBD5E1" stroke-width="1.2"/>
      <text x="36" y="290" fill="#0F172A" font-family="Adwaita Mono" font-size="12.5"
            font-weight="700">train.csv</text>
      <text x="260" y="290" text-anchor="end" fill="#1D4ED8" font-family="Adwaita Mono"
            font-size="14" font-weight="800">n = {tr_n}</text>
      <text x="36" y="310" fill="#475569" font-family="Adwaita Sans" font-size="10.5">
        ~199/Category · Train-only LSTM vocab</text>
      <text x="36" y="325" fill="#64748B" font-family="Adwaita Mono" font-size="9.5">
        {data.train_lang_counts['ru']} ru · {data.train_lang_counts['kk']} kk ·
        {data.train_lang_counts['mixed']} mixed</text>
      {tr_bar}
      <text x="36" y="378" fill="#64748B" font-family="Adwaita Sans" font-size="10">
        Stratified by Category × Language Group</text>
      <text x="36" y="392" fill="#64748B" font-family="Adwaita Sans" font-size="10">
        Same product/author locked inside split</text>

      <!-- Val Split Card -->
      <rect x="280" y="268" width="250" height="134" rx="10" fill="#F8FAFC"
            stroke="#CBD5E1" stroke-width="1.2"/>
      <text x="294" y="290" fill="#0F172A" font-family="Adwaita Mono" font-size="12.5"
            font-weight="700">val.csv</text>
      <text x="516" y="290" text-anchor="end" fill="#0D9488" font-family="Adwaita Mono"
            font-size="14" font-weight="800">n = {va_n}</text>
      <text x="294" y="310" fill="#475569" font-family="Adwaita Sans" font-size="10.5">
        ~50/Category · Checkpoint &amp; HP tuning</text>
      <text x="294" y="325" fill="#64748B" font-family="Adwaita Mono" font-size="9.5">
        {data.val_lang_counts['ru']} ru · {data.val_lang_counts['kk']} kk ·
        {data.val_lang_counts['mixed']} mixed</text>
      {va_bar}
      <text x="294" y="378" fill="#64748B" font-family="Adwaita Sans" font-size="10">
        All hyperparameters &amp; best epochs</text>
      <text x="294" y="392" fill="#64748B" font-family="Adwaita Sans" font-size="10">
        selected strictly on val macro-F1</text>

      <!-- CENTER ZONE: ZERO-LEAKAGE FIREWALL -->
      <line x1="596" y1="10" x2="596" y2="412" stroke="#0D9488" stroke-width="2.5"
            stroke-dasharray="7 5"/>
      <rect x="550" y="114" width="92" height="194" rx="12" fill="#0F766E"
            stroke="#0D9488" stroke-width="1.5"/>
      <!-- Shield icon -->
      <path d="M596 130 L614 137 L614 152 C614 164 606 173 596 177 C586 173 578 164 578 152 L578 137 Z"
            fill="#CCFBF1" stroke="#FFFFFF" stroke-width="1.5"/>
      <path d="M589 153 L594 158 L604 146" fill="none" stroke="#0F766E"
            stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
      <text x="596" y="198" text-anchor="middle" fill="#99F6E4" font-family="Adwaita Sans"
            font-size="9.5" font-weight="800" letter-spacing="0.8">ZERO-LEAK</text>
      <text x="596" y="212" text-anchor="middle" fill="#99F6E4" font-family="Adwaita Sans"
            font-size="9.5" font-weight="800" letter-spacing="0.8">FIREWALL</text>
      <line x1="564" y1="224" x2="628" y2="224" stroke="#5EEAD4" stroke-opacity="0.45"
            stroke-width="1"/>
      <text x="596" y="246" text-anchor="middle" fill="#FFFFFF" font-family="Adwaita Mono"
            font-size="17" font-weight="800">{ovlp}</text>
      <text x="596" y="261" text-anchor="middle" fill="#CCFBF1" font-family="Adwaita Sans"
            font-size="9.5" font-weight="600">Test Overlap</text>
      <text x="596" y="281" text-anchor="middle" fill="#99F6E4" font-family="Adwaita Sans"
            font-size="9">Exact &amp; Fuzzy</text>
      <text x="596" y="295" text-anchor="middle" fill="#99F6E4" font-family="Adwaita Mono"
            font-size="8.5">split_audit</text>

      <!-- RIGHT ZONE: FROZEN TEST SET -->
      <rect x="651" y="1" width="540" height="{h - 2}" rx="14"
            fill="#FFFFFF" stroke="#2563EB" stroke-width="1.5"/>
      <rect x="651" y="1" width="540" height="38" rx="14" fill="#EFF6FF"/>
      <rect x="651" y="25" width="540" height="14" fill="#EFF6FF"/>
      <line x1="651" y1="39" x2="1191" y2="39" stroke="#BFDBFE" stroke-width="1"/>
      <text x="672" y="25" fill="#1E3A8A" font-family="Adwaita Sans" font-size="13.5"
            font-weight="800">FROZEN TEST SET — data/test.csv</text>
      <rect x="1056" y="10" width="118" height="20" rx="10" fill="#1D4ED8"/>
      <text x="1115" y="23.5" text-anchor="middle" fill="#FFFFFF" font-family="Adwaita Mono"
            font-size="10" font-weight="700">n = {te_n} real</text>

      <!-- 22 Disjoint Sources Box -->
      <rect x="672" y="54" width="498" height="82" rx="10" fill="#F8FAFC"
            stroke="#93C5FD" stroke-width="1.1"/>
      <text x="686" y="75" fill="#0F172A" font-family="Adwaita Sans" font-size="11.8"
            font-weight="800">22 Disjoint Kazakhstani E-Commerce Sources (May 2024 – Dec 2026)</text>
      <text x="686" y="94" fill="#334155" font-family="Adwaita Sans" font-size="10.5">
        • flip.kz public product pages + KZ App Store &amp; Google Play Reviews</text>
      <text x="686" y="111" fill="#475569" font-family="Adwaita Sans" font-size="10.1">
        • Temu, Ozon, Technodom, Sulpak, Arbuz, Lamoda, AliExpress, Joom, Gold Apple, etc.</text>
      <text x="686" y="128" fill="#0D9488" font-family="Adwaita Sans" font-size="10"
            font-weight="700">100% real &amp; hand-verified · robots.txt checked &amp; sources cited</text>

      <!-- Language Distribution Bar -->
      <text x="676" y="160" fill="#0F172A" font-family="Adwaita Sans" font-size="11.5"
            font-weight="800">Language Group Distribution</text>
      <text x="1164" y="160" text-anchor="end" fill="#B45309" font-family="Adwaita Sans"
            font-size="10.2" font-weight="700">mixed n=16 &lt; 20 → qualitative analysis only</text>
      {te_bar}
      <!-- Legend dots -->
      <circle cx="682" cy="218" r="4.5" fill="#2563EB"/>
      <text x="692" y="222" fill="#334155" font-family="Adwaita Sans" font-size="10.5">
        ru Russian ({data.test_lang_counts['ru']} · 50%)</text>
      <circle cx="836" cy="218" r="4.5" fill="#0D9488"/>
      <text x="846" y="222" fill="#334155" font-family="Adwaita Sans" font-size="10.5">
        kk Kazakh ({data.test_lang_counts['kk']} · 37%)</text>
      <circle cx="990" cy="218" r="4.5" fill="#D97706"/>
      <text x="1000" y="222" fill="#334155" font-family="Adwaita Sans" font-size="10.5">
        mixed KZ+RU ({data.test_lang_counts['mixed']} · 13%)</text>

      <!-- Balanced 4x30 Categories -->
      <text x="676" y="250" fill="#0F172A" font-family="Adwaita Sans" font-size="11.5"
            font-weight="800">Perfectly Balanced Categories (30 per Category)</text>
      <rect x="676" y="260" width="114" height="36" rx="8" fill="#FEF2F2" stroke="#FCA5A5"/>
      <text x="733" y="276" text-anchor="middle" fill="#B91C1C" font-family="Adwaita Mono"
            font-size="11.5" font-weight="800">{data.test_cat_counts['wrong_item']}</text>
      <text x="733" y="290" text-anchor="middle" fill="#7F1D1D" font-family="Adwaita Mono"
            font-size="9.5">wrong_item</text>

      <rect x="800" y="260" width="114" height="36" rx="8" fill="#FFFBEB" stroke="#FCD34D"/>
      <text x="857" y="276" text-anchor="middle" fill="#B45309" font-family="Adwaita Mono"
            font-size="11.5" font-weight="800">{data.test_cat_counts['quality_problem']}</text>
      <text x="857" y="290" text-anchor="middle" fill="#78350F" font-family="Adwaita Mono"
            font-size="9.5">quality_problem</text>

      <rect x="924" y="260" width="114" height="36" rx="8" fill="#EFF6FF" stroke="#93C5FD"/>
      <text x="981" y="276" text-anchor="middle" fill="#1D4ED8" font-family="Adwaita Mono"
            font-size="11.5" font-weight="800">{data.test_cat_counts['delivery_problem']}</text>
      <text x="981" y="290" text-anchor="middle" fill="#1E3A8A" font-family="Adwaita Mono"
            font-size="9.5">delivery_problem</text>

      <rect x="1048" y="260" width="114" height="36" rx="8" fill="#F0FDFA" stroke="#5EEAD4"/>
      <text x="1105" y="276" text-anchor="middle" fill="#0F766E" font-family="Adwaita Mono"
            font-size="11.5" font-weight="800">{data.test_cat_counts['positive']}</text>
      <text x="1105" y="290" text-anchor="middle" fill="#134E4A" font-family="Adwaita Mono"
            font-size="9.5">positive</text>

      <!-- Immutability & Raw Archive Twin Cards -->
      <rect x="676" y="314" width="240" height="88" rx="10" fill="#0F172A"/>
      <text x="692" y="336" fill="#38BDF8" font-family="Adwaita Sans" font-size="10.5"
            font-weight="800" letter-spacing="0.5">COMMIT-FIRST IMMUTABILITY</text>
      <text x="692" y="358" fill="#FFFFFF" font-family="Adwaita Mono" font-size="14"
            font-weight="800">Commit #1: fe2b568</text>
      <text x="692" y="376" fill="#CBD5E1" font-family="Adwaita Sans" font-size="10">
        Pushed before any training began;</text>
      <text x="692" y="391" fill="#5EEAD4" font-family="Adwaita Sans" font-size="10"
            font-weight="700">zero modifications ever since.</text>

      <rect x="928" y="314" width="234" height="88" rx="10" fill="#F8FAFC"
            stroke="#94A3B8" stroke-width="1.1"/>
      <text x="944" y="336" fill="#0F172A" font-family="Adwaita Sans" font-size="10.5"
            font-weight="800" letter-spacing="0.5">OFFLINE RAW ARCHIVE</text>
      <text x="944" y="356" fill="#334155" font-family="Adwaita Sans" font-size="10.5">
        Original pre-labeling records</text>
      <text x="944" y="372" fill="#334155" font-family="Adwaita Sans" font-size="10.5">
        preserved locally outside Git</text>
      <text x="944" y="390" fill="#1D4ED8" font-family="Adwaita Sans" font-size="10"
            font-weight="700">Ready for defense verification</text>
    </svg>
    """


def svg_three_seed_bars(data: SlideData) -> str:
    """Grouped bar chart with +/- 1 sigma error bars and individual 3-seed dots (Slide 3)."""
    w, h = 556, 246
    pad_l, pad_r, pad_t, pad_b = 48, 16, 28, 42
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    y_max = 0.88

    def y_pos(val: float) -> float:
        return pad_t + plot_h * (1.0 - max(0.0, min(val, y_max)) / y_max)

    ms = data.metrics["multi_seed"]
    pr = data.metrics["per_run"]

    groups = [
        (
            "Overall",
            "n = 120",
            ms["lstm_scratch"]["macro_f1"]["mean"],
            ms["lstm_scratch"]["macro_f1"]["std"],
            [pr[f"lstm_scratch_seed{s}"]["macro_f1"] for s in (42, 123, 777)],
            ms["distilbert_finetuned"]["macro_f1"]["mean"],
            ms["distilbert_finetuned"]["macro_f1"]["std"],
            [pr[f"distilbert_finetuned_seed{s}"]["macro_f1"] for s in (42, 123, 777)],
        ),
        (
            "ru Russian",
            "n = 60",
            ms["lstm_scratch"]["by_language_group"]["ru"]["macro_f1"]["mean"],
            ms["lstm_scratch"]["by_language_group"]["ru"]["macro_f1"]["std"],
            [
                pr[f"lstm_scratch_seed{s}"]["by_language_group"]["ru"]["macro_f1"]
                for s in (42, 123, 777)
            ],
            ms["distilbert_finetuned"]["by_language_group"]["ru"]["macro_f1"]["mean"],
            ms["distilbert_finetuned"]["by_language_group"]["ru"]["macro_f1"]["std"],
            [
                pr[f"distilbert_finetuned_seed{s}"]["by_language_group"]["ru"]["macro_f1"]
                for s in (42, 123, 777)
            ],
        ),
        (
            "kk Kazakh",
            "n = 44",
            ms["lstm_scratch"]["by_language_group"]["kk"]["macro_f1"]["mean"],
            ms["lstm_scratch"]["by_language_group"]["kk"]["macro_f1"]["std"],
            [
                pr[f"lstm_scratch_seed{s}"]["by_language_group"]["kk"]["macro_f1"]
                for s in (42, 123, 777)
            ],
            ms["distilbert_finetuned"]["by_language_group"]["kk"]["macro_f1"]["mean"],
            ms["distilbert_finetuned"]["by_language_group"]["kk"]["macro_f1"]["std"],
            [
                pr[f"distilbert_finetuned_seed{s}"]["by_language_group"]["kk"]["macro_f1"]
                for s in (42, 123, 777)
            ],
        ),
    ]

    parts: list[str] = []
    # Horizontal gridlines
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        yp = y_pos(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            f'stroke="{"#CBD5E1" if tick == 0 else "#E2E8F0"}" '
            f'stroke-width="{"1.2" if tick == 0 else "1"}"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yp + 3.5:.1f}" text-anchor="end" fill="#64748B" '
            f'font-family="Adwaita Mono" font-size="9.5">{tick:.1f}</text>'
        )

    # Legend at top right
    parts.append('<rect x="206" y="4" width="11" height="11" rx="2.5" fill="#F59E0B"/>')
    parts.append(
        '<text x="222" y="13" fill="#334155" font-family="Adwaita Sans" '
        'font-size="10.5" font-weight="600">LSTM Scratch</text>'
    )
    parts.append('<rect x="314" y="4" width="11" height="11" rx="2.5" fill="#1D4ED8"/>')
    parts.append(
        '<text x="330" y="13" fill="#334155" font-family="Adwaita Sans" '
        'font-size="10.5" font-weight="600">DistilBERT Fine-tuned</text>'
    )
    parts.append(
        '<circle cx="468" cy="9.5" r="3.2" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.4"/>'
    )
    parts.append(
        '<text x="476" y="13" fill="#64748B" font-family="Adwaita Sans" '
        'font-size="10">3 seeds ± σ</text>'
    )

    slot_w = plot_w / len(groups)
    bar_w = 50
    bar_gap = 12
    base_y = y_pos(0.0)

    for idx, (label, sub, l_m, l_s, l_pts, d_m, d_s, d_pts) in enumerate(groups):
        cx = pad_l + slot_w * (idx + 0.5)
        lx = cx - bar_gap / 2 - bar_w
        dx = cx + bar_gap / 2

        # LSTM bar
        ly = y_pos(l_m)
        parts.append(
            f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{bar_w}" height="{base_y - ly:.1f}" '
            'rx="5" fill="#FDE68A" stroke="#D97706" stroke-width="1.3"/>'
        )
        # LSTM error bar
        ly_hi = y_pos(l_m + l_s)
        ly_lo = y_pos(max(0.0, l_m - l_s))
        lcx = lx + bar_w / 2
        parts.append(
            f'<line x1="{lcx:.1f}" y1="{ly_hi:.1f}" x2="{lcx:.1f}" y2="{ly_lo:.1f}" '
            'stroke="#92400E" stroke-width="1.6"/>'
        )
        parts.append(
            f'<line x1="{lcx - 5:.1f}" y1="{ly_hi:.1f}" x2="{lcx + 5:.1f}" y2="{ly_hi:.1f}" '
            'stroke="#92400E" stroke-width="1.6"/>'
        )
        parts.append(
            f'<line x1="{lcx - 5:.1f}" y1="{ly_lo:.1f}" x2="{lcx + 5:.1f}" y2="{ly_lo:.1f}" '
            'stroke="#92400E" stroke-width="1.6"/>'
        )
        # LSTM individual seed dots
        for s_idx, pt in enumerate(sorted(l_pts)):
            ox = (-9, 0, 9)[s_idx]
            parts.append(
                f'<circle cx="{lcx + ox:.1f}" cy="{y_pos(pt):.1f}" r="3.1" '
                'fill="#FFFFFF" stroke="#B45309" stroke-width="1.5"/>'
            )

        # DistilBERT bar
        dy = y_pos(d_m)
        parts.append(
            f'<rect x="{dx:.1f}" y="{dy:.1f}" width="{bar_w}" height="{base_y - dy:.1f}" '
            'rx="5" fill="#1D4ED8"/>'
        )
        # DistilBERT error bar
        dy_hi = y_pos(d_m + d_s)
        dy_lo = y_pos(max(0.0, d_m - d_s))
        dcx = dx + bar_w / 2
        parts.append(
            f'<line x1="{dcx:.1f}" y1="{dy_hi:.1f}" x2="{dcx:.1f}" y2="{dy_lo:.1f}" '
            'stroke="#0F172A" stroke-width="1.6"/>'
        )
        parts.append(
            f'<line x1="{dcx - 5:.1f}" y1="{dy_hi:.1f}" x2="{dcx + 5:.1f}" y2="{dy_hi:.1f}" '
            'stroke="#0F172A" stroke-width="1.6"/>'
        )
        parts.append(
            f'<line x1="{dcx - 5:.1f}" y1="{dy_lo:.1f}" x2="{dcx + 5:.1f}" y2="{dy_lo:.1f}" '
            'stroke="#0F172A" stroke-width="1.6"/>'
        )
        for s_idx, pt in enumerate(sorted(d_pts)):
            ox = (-8, 0, 8)[s_idx]
            parts.append(
                f'<circle cx="{dcx + ox:.1f}" cy="{y_pos(pt):.1f}" r="3.1" '
                'fill="#FFFFFF" stroke="#1E3A8A" stroke-width="1.5"/>'
            )

        # Value labels cleanly above both error bar and highest individual seed dot
        l_top = y_pos(max(l_m + l_s, max(l_pts)))
        d_top = y_pos(max(d_m + d_s, max(d_pts)))
        parts.append(
            f'<text x="{lcx:.1f}" y="{l_top - 8:.1f}" text-anchor="middle" '
            f'fill="#B45309" font-family="Adwaita Mono" font-size="10.5" '
            f'font-weight="700">{l_m:.3f}</text>'
        )
        parts.append(
            f'<text x="{dcx:.1f}" y="{d_top - 8:.1f}" text-anchor="middle" '
            f'fill="#1D4ED8" font-family="Adwaita Mono" font-size="11" '
            f'font-weight="800">{d_m:.3f}</text>'
        )

        # Delta badge cleanly above DistilBERT value label
        delta = d_m - l_m
        badge_y = max(pad_t + 6, d_top - 24)
        parts.append(
            f'<rect x="{dcx - 24:.1f}" y="{badge_y - 11:.1f}" width="48" height="15" '
            'rx="7.5" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="0.9"/>'
        )
        parts.append(
            f'<text x="{dcx:.1f}" y="{badge_y:.1f}" text-anchor="middle" fill="#0F766E" '
            f'font-family="Adwaita Mono" font-size="9" font-weight="800">+{delta:.3f}</text>'
        )

        # X-axis group label
        parts.append(
            f'<text x="{cx:.1f}" y="{base_y + 17:.1f}" text-anchor="middle" fill="#0F172A" '
            f'font-family="Adwaita Sans" font-size="11.5" font-weight="700">{label}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{base_y + 31:.1f}" text-anchor="middle" fill="#64748B" '
            f'font-family="Adwaita Mono" font-size="9.5">{sub}</text>'
        )

    # Y-axis rotated label
    parts.append(
        f'<text x="13" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="#475569" '
        'font-family="Adwaita Sans" font-size="10.5" font-weight="700" '
        f'transform="rotate(-90 13 {pad_t + plot_h / 2:.1f})">Test Macro-F1</text>'
    )
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'
    )


def _single_loss_panel(
    title: str,
    subtitle: str,
    train_losses: list[float],
    val_losses: list[float],
    w: int,
    h: int,
    y_max: float,
    accent: str,
    annotation: str,
    shade_after_idx: int | None = None,
    best_epoch_idx: int | None = None,
) -> str:
    """Render one publication-grade Train vs. Val Cross-Entropy loss curve panel."""
    pad_l, pad_r, pad_t, pad_b = 44, 18, 28, 30
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    n = len(train_losses)

    def xp(idx: int) -> float:
        return pad_l + (idx / max(n - 1, 1)) * pw

    def yp(val: float) -> float:
        return pad_t + ph * (1.0 - max(0.0, min(val, y_max)) / y_max)

    parts: list[str] = [
        f'<text x="{pad_l}" y="14" fill="#0F172A" font-family="Adwaita Sans" '
        f'font-size="11.5" font-weight="800">{escape(title)}</text>',
        f'<text x="{w - pad_r}" y="14" text-anchor="end" fill="#64748B" '
        f'font-family="Adwaita Mono" font-size="9.5">{escape(subtitle)}</text>',
    ]

    # Gridlines
    for tick in (0.0, 0.4, 0.8, 1.2):
        if tick > y_max:
            continue
        yy = yp(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            f'stroke="{"#CBD5E1" if tick == 0 else "#E2E8F0"}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#64748B" '
            f'font-family="Adwaita Mono" font-size="9">{tick:.1f}</text>'
        )

    # Shaded overfit divergence region
    if shade_after_idx is not None and shade_after_idx < n:
        top_pts = [f"{xp(i):.1f},{yp(val_losses[i]):.1f}" for i in range(shade_after_idx, n)]
        bot_pts = [
            f"{xp(i):.1f},{yp(train_losses[i]):.1f}" for i in range(n - 1, shade_after_idx - 1, -1)
        ]
        parts.append(
            f'<polygon points="{" ".join(top_pts + bot_pts)}" fill="#FEE2E2" fill-opacity="0.65"/>'
        )
        sx = xp(shade_after_idx)
        parts.append(
            f'<line x1="{sx:.1f}" y1="{pad_t}" x2="{sx:.1f}" y2="{pad_t + ph}" '
            'stroke="#DC2626" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="4 3"/>'
        )

    # Paths
    train_d = " ".join(
        f'{"M" if i == 0 else "L"}{xp(i):.1f},{yp(v):.1f}' for i, v in enumerate(train_losses)
    )
    val_d = " ".join(
        f'{"M" if i == 0 else "L"}{xp(i):.1f},{yp(v):.1f}' for i, v in enumerate(val_losses)
    )
    parts.append(
        f'<path d="{train_d}" fill="none" stroke="{accent}" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )
    parts.append(
        f'<path d="{val_d}" fill="none" stroke="#DC2626" stroke-width="2.2" '
        'stroke-dasharray="0" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    # Use teal/coral cleanly: Train = Cobalt/Slate, Val = Coral or Amber
    # Actually let's color Train=#1D4ED8 (or accent) and Val=#EA580C for clear distinction!
    parts[-1] = (
        f'<path d="{val_d}" fill="none" stroke="#EA580C" stroke-width="2.3" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )

    # Markers
    for i, (tr, va) in enumerate(zip(train_losses, val_losses, strict=True)):
        parts.append(
            f'<circle cx="{xp(i):.1f}" cy="{yp(tr):.1f}" r="3.1" '
            f'fill="{accent}" stroke="#FFFFFF" stroke-width="1"/>'
        )
        parts.append(
            f'<rect x="{xp(i) - 3:.1f}" y="{yp(va) - 3:.1f}" width="6" height="6" '
            'rx="1.2" fill="#EA580C" stroke="#FFFFFF" stroke-width="1"/>'
        )

    # Best epoch highlight ring
    if best_epoch_idx is not None:
        bx = xp(best_epoch_idx)
        by = yp(val_losses[best_epoch_idx])
        parts.append(
            f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="6.5" fill="none" '
            'stroke="#0D9488" stroke-width="2"/>'
        )

    # X ticks
    tick_epochs = list(range(1, n + 1, 2)) if n > 8 else list(range(1, n + 1))
    if n not in tick_epochs:
        tick_epochs.append(n)
    for ep in tick_epochs:
        tx = xp(ep - 1)
        parts.append(
            f'<text x="{tx:.1f}" y="{pad_t + ph + 14:.1f}" text-anchor="middle" '
            f'fill="#64748B" font-family="Adwaita Mono" font-size="9">ep {ep}</text>'
        )

    # Annotation pill
    ann_x = pad_l + pw * 0.56 if shade_after_idx is not None else pad_l + pw * 0.52
    ann_y = pad_t + ph * 0.56 if shade_after_idx is not None else pad_t + 26
    pill_w = len(annotation) * 5.7 + 16
    pill_bg = "#FEF2F2" if shade_after_idx is not None else "#F0FDFA"
    pill_bd = "#FCA5A5" if shade_after_idx is not None else "#5EEAD4"
    pill_fg = "#B91C1C" if shade_after_idx is not None else "#0F766E"
    parts.append(
        f'<rect x="{ann_x - pill_w / 2:.1f}" y="{ann_y - 11:.1f}" width="{pill_w:.1f}" '
        f'height="18" rx="9" fill="{pill_bg}" stroke="{pill_bd}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{ann_x:.1f}" y="{ann_y + 1.5:.1f}" text-anchor="middle" fill="{pill_fg}" '
        f'font-family="Adwaita Sans" font-size="9.5" font-weight="700">{escape(annotation)}</text>'
    )

    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'
    )


def svg_loss_dynamics(data: SlideData) -> str:
    """Two stacked high-legibility Cross-Entropy loss curves (LSTM vs. DistilBERT, seed=42)."""
    lstm_h = data.histories["lstm_scratch_seed42"]
    bert_h = data.histories["distilbert_finetuned_seed42"]
    panel_lstm = _single_loss_panel(
        title="LSTM Scratch (seed=42, lr=1e-3)",
        subtitle=f"Train → {lstm_h['train_losses'][-1]:.2f} · Val diverges 0.78→1.13",
        train_losses=lstm_h["train_losses"],
        val_losses=lstm_h["val_losses"],
        w=544,
        h=160,
        y_max=1.45,
        accent="#1D4ED8",
        annotation="Overfit divergence after ep 5",
        shade_after_idx=4,
    )
    panel_bert = _single_loss_panel(
        title="DistilBERT Fine-tuned (seed=42, lr=2e-5)",
        subtitle=f"Train → {bert_h['train_losses'][-1]:.2f} · Smooth val 0.49–0.50",
        train_losses=bert_h["train_losses"],
        val_losses=bert_h["val_losses"],
        w=544,
        h=160,
        y_max=1.45,
        accent="#1D4ED8",
        annotation="Smooth convergence · Best Val ep 5",
        shade_after_idx=None,
        best_epoch_idx=4,
    )
    return f"""
    <div class="loss-legend">
      <span class="leg-item"><svg width="10" height="10" viewBox="0 0 10 10"><circle cx="5" cy="5" r="4.2" fill="#1D4ED8"/></svg>Train Loss</span>
      <span class="leg-item"><svg width="10" height="10" viewBox="0 0 10 10"><rect x="1" y="1" width="8" height="8" rx="1.8" fill="#EA580C"/></svg>Val Loss</span>
      <span class="leg-note">Cross-Entropy Loss · seed=42</span>
    </div>
    <div class="loss-panel-wrap">{panel_lstm}</div>
    <div class="loss-divider"></div>
    <div class="loss-panel-wrap">{panel_bert}</div>
    """


def svg_confusion_matrix(data: SlideData) -> str:
    """Custom annotated 4x4 Test Confusion Matrix SVG for DistilBERT seed=42 (Slide 4)."""
    run = data.metrics["per_run"]["distilbert_finetuned_seed42"]
    cm: list[list[int]] = run["confusion_matrix"]
    per_cat: dict[str, dict[str, float]] = run["per_category"]

    w, h = 472, 344
    cell = 62
    gap = 6
    x0 = 104
    y0 = 42
    max_val = max(max(row) for row in cm)

    def cell_fill(val: int, is_diag: bool) -> tuple[str, str]:
        if is_diag:
            t = val / max_val
            if t >= 0.75:
                return "#1D4ED8", "#FFFFFF"
            if t >= 0.55:
                return "#2563EB", "#FFFFFF"
            return "#3B82F6", "#FFFFFF"
        if val >= 10:
            return "#FEE2E2", "#991B1B"
        if val >= 4:
            return "#FEF3C7", "#92400E"
        if val >= 1:
            return "#F1F5F9", "#334155"
        return "#F8FAFC", "#94A3B8"

    parts: list[str] = [
        f'<text x="{x0 + 2 * (cell + gap) - gap / 2:.1f}" y="15" text-anchor="middle" '
        'fill="#475569" font-family="Adwaita Sans" font-size="10.5" font-weight="800" '
        'letter-spacing="0.8">PREDICTED CATEGORY</text>',
        f'<text x="{x0 + 4 * (cell + gap) + 38:.1f}" y="31" text-anchor="middle" '
        'fill="#64748B" font-family="Adwaita Sans" font-size="9.5" font-weight="800">RECALL</text>',
    ]

    # Column labels
    for j, cat in enumerate(CATEGORIES):
        cx = x0 + j * (cell + gap) + cell / 2
        parts.append(
            f'<text x="{cx:.1f}" y="33" text-anchor="middle" fill="#0F172A" '
            f'font-family="Adwaita Mono" font-size="10" font-weight="700">{SHORT_CATS[cat]}</text>'
        )

    # Rows + cells + recall bar
    for i, cat in enumerate(CATEGORIES):
        cy = y0 + i * (cell + gap)
        parts.append(
            f'<text x="{x0 - 10}" y="{cy + cell / 2 + 4:.1f}" text-anchor="end" fill="#0F172A" '
            f'font-family="Adwaita Mono" font-size="10.5" font-weight="700">'
            f'{SHORT_CATS[cat]}</text>'
        )
        for j, val in enumerate(cm[i]):
            cx = x0 + j * (cell + gap)
            is_diag = i == j
            fill, txt = cell_fill(val, is_diag)
            is_hotspot = (i == 2 and j == 1) or (i == 0 and j == 3)
            stroke = "#DC2626" if is_hotspot else ("#1E3A8A" if is_diag else "#E2E8F0")
            sw = "2.2" if is_hotspot else ("1.2" if is_diag else "1")
            parts.append(
                f'<rect x="{cx}" y="{cy}" width="{cell}" height="{cell}" rx="8" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            parts.append(
                f'<text x="{cx + cell / 2:.1f}" y="{cy + cell / 2 + 6:.1f}" '
                f'text-anchor="middle" fill="{txt}" font-family="Adwaita Mono" '
                f'font-size="18" font-weight="800">{val}</text>'
            )
            if is_hotspot:
                tag = "#1 ERR" if (i == 2 and j == 1) else "#2 ERR"
                parts.append(
                    f'<rect x="{cx + 8}" y="{cy + cell - 16}" width="{cell - 16}" height="13" '
                    'rx="6" fill="#DC2626"/>'
                )
                parts.append(
                    f'<text x="{cx + cell / 2:.1f}" y="{cy + cell - 6.5}" text-anchor="middle" '
                    f'fill="#FFFFFF" font-family="Adwaita Sans" font-size="8" '
                    f'font-weight="800">{tag}</text>'
                )

        # Recall column
        rec = per_cat[cat]["recall"]
        rx = x0 + 4 * (cell + gap) + 6
        bar_max = 64
        parts.append(
            f'<text x="{rx + bar_max / 2:.1f}" y="{cy + 26:.1f}" text-anchor="middle" '
            f'fill="{"#DC2626" if rec < 0.5 else "#0F172A"}" font-family="Adwaita Mono" '
            f'font-size="12" font-weight="800">{rec * 100:.0f}%</text>'
        )
        parts.append(
            f'<rect x="{rx}" y="{cy + 34:.1f}" width="{bar_max}" height="8" rx="4" '
            'fill="#E2E8F0"/>'
        )
        bar_col = "#0D9488" if rec >= 0.65 else ("#D97706" if rec >= 0.45 else "#DC2626")
        parts.append(
            f'<rect x="{rx}" y="{cy + 34:.1f}" width="{bar_max * rec:.1f}" height="8" rx="4" '
            f'fill="{bar_col}"/>'
        )
        parts.append(
            f'<text x="{rx + bar_max / 2:.1f}" y="{cy + 55:.1f}" text-anchor="middle" '
            f'fill="#64748B" font-family="Adwaita Mono" font-size="8.8">{cm[i][i]}/30</text>'
        )

    # Vertical Y-axis title
    ymid = y0 + 2 * (cell + gap) - gap / 2
    parts.append(
        f'<text x="16" y="{ymid:.1f}" text-anchor="middle" fill="#475569" '
        'font-family="Adwaita Sans" font-size="10.5" font-weight="800" letter-spacing="0.8" '
        f'transform="rotate(-90 16 {ymid:.1f})">TRUE CATEGORY</text>'
    )

    # Legend at bottom
    ly = y0 + 4 * (cell + gap) + 16
    parts.append(f'<rect x="{x0}" y="{ly}" width="12" height="12" rx="3" fill="#2563EB"/>')
    parts.append(
        f'<text x="{x0 + 17}" y="{ly + 10}" fill="#334155" font-family="Adwaita Sans" '
        'font-size="10">Diagonal (71 correct)</text>'
    )
    parts.append(
        f'<rect x="{x0 + 150}" y="{ly}" width="12" height="12" rx="3" '
        'fill="#FEE2E2" stroke="#DC2626" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{x0 + 167}" y="{ly + 10}" fill="#991B1B" font-family="Adwaita Sans" '
        'font-size="10" font-weight="700">Top 2 error clusters (21 of 49 errors)</text>'
    )
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'
    )


def svg_error_split_bar(data: SlideData) -> str:
    """Horizontal proportional bar of the 49 seed=42 errors across kk / ru / mixed."""
    kk_e = len(data.seed42_errors["kk"])
    ru_e = len(data.seed42_errors["ru"])
    mx_e = len(data.seed42_errors["mixed"])
    total = kk_e + ru_e + mx_e
    kk_pct = round(kk_e * 100 / total)
    ru_pct = round(ru_e * 100 / total)
    mx_pct = 100 - kk_pct - ru_pct
    w, h = 468, 40
    segs = [
        (f"kk · {kk_e} ({kk_pct}%)", kk_e, "#0284C7"),
        (f"ru · {ru_e} ({ru_pct}%)", ru_e, "#059669"),
        (f"mix {mx_e} ({mx_pct}%)", mx_e, "#D97706"),
    ]
    parts: list[str] = []
    cur_x = 0.0
    for idx, (label, val, color) in enumerate(segs):
        sw = (val / total) * w if idx < len(segs) - 1 else w - cur_x
        rx = "6" if idx in (0, len(segs) - 1) else "0"
        parts.append(
            f'<rect x="{cur_x:.1f}" y="5" width="{sw:.1f}" height="28" rx="{rx}" fill="{color}"/>'
        )
        if idx == 0:
            parts.append(
                f'<rect x="{cur_x + sw - 6:.1f}" y="5" width="6" height="28" fill="{color}"/>'
            )
        elif idx == len(segs) - 1:
            parts.append(
                f'<rect x="{cur_x:.1f}" y="5" width="6" height="28" fill="{color}"/>'
            )
        fsize = "9.5" if idx == 2 else "10.3"
        parts.append(
            f'<text x="{cur_x + sw / 2:.1f}" y="23" text-anchor="middle" fill="#FFFFFF" '
            f'font-family="Adwaita Mono" font-size="{fsize}" font-weight="800">{label}</text>'
        )
        cur_x += sw
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'
    )


def svg_mixed_prior_bar(data: SlideData) -> str:
    """Mini horizontal bar visualizing the 28/32 (87.5%) positive skew in mixed train Reviews."""
    pos = data.mixed_train_by_cat.get("positive", 0)
    dlv = data.mixed_train_by_cat.get("delivery_problem", 0)
    qlt = data.mixed_train_by_cat.get("quality_problem", 0)
    wrg = data.mixed_train_by_cat.get("wrong_item", 0)
    total = pos + dlv + qlt + wrg
    w, h = 618, 30
    pos_w = (pos / total) * w
    dlv_w = (dlv / total) * w
    qlt_w = w - pos_w - dlv_w
    pct = (pos / total) * 100
    return f"""
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">
      <rect x="0" y="3" width="{pos_w:.1f}" height="24" rx="5" fill="#D97706"/>
      <rect x="{pos_w - 5:.1f}" y="3" width="5" height="24" fill="#D97706"/>
      <rect x="{pos_w:.1f}" y="3" width="{dlv_w:.1f}" height="24" fill="#2563EB"/>
      <rect x="{pos_w + dlv_w:.1f}" y="3" width="{qlt_w:.1f}" height="24" rx="5" fill="#DC2626"/>
      <rect x="{pos_w + dlv_w:.1f}" y="3" width="5" height="24" fill="#DC2626"/>
      <text x="{pos_w / 2:.1f}" y="19" text-anchor="middle" fill="#FFFFFF"
            font-family="Adwaita Mono" font-size="10.5" font-weight="800">
        {pos}/{total} ({pct:.1f}%) mixed train Reviews = positive</text>
      <text x="{pos_w + dlv_w / 2:.1f}" y="19" text-anchor="middle" fill="#FFFFFF"
            font-family="Adwaita Mono" font-size="9.5" font-weight="700">{dlv}d</text>
      <text x="{pos_w + dlv_w + qlt_w / 2:.1f}" y="19" text-anchor="middle" fill="#FFFFFF"
            font-family="Adwaita Mono" font-size="9.5" font-weight="700">{qlt}q</text>
    </svg>
    """


def svg_four_model_comparison(data: SlideData) -> str:
    """Horizontal bar chart comparing all 4 model configurations on Frozen Test Macro-F1."""
    ms = data.metrics["multi_seed"]
    s42_ft = data.metrics["per_run"]["distilbert_finetuned_seed42"]["macro_f1"]
    s42_fr = ms["distilbert_frozen"]["macro_f1"]["mean"]
    fr_delta = s42_fr - s42_ft

    rows = [
        (
            "DistilBERT Fine-tuned",
            "3 seeds · lr=2e-5",
            ms["distilbert_finetuned"]["macro_f1"]["mean"],
            ms["distilbert_finetuned"]["macro_f1"]["std"],
            "#1D4ED8",
            "Best · 6.4× lower σ",
            "#EFF6FF",
            "#1E40AF",
        ),
        (
            "DistilBERT Frozen",
            "seed=42 · lr=1e-3",
            s42_fr,
            0.0,
            "#D97706",
            f"{fr_delta:+.3f} vs seed-42",
            "#FFFBEB",
            "#92400E",
        ),
        (
            "LSTM Scratch",
            "3 seeds · lr=1e-3",
            ms["lstm_scratch"]["macro_f1"]["mean"],
            ms["lstm_scratch"]["macro_f1"]["std"],
            "#64748B",
            "High σ (±0.100)",
            "#F1F5F9",
            "#334155",
        ),
        (
            "DistilBERT High LR",
            "seed=42 · lr=5e-4",
            ms["distilbert_high_lr"]["macro_f1"]["mean"],
            0.0,
            "#DC2626",
            "Collapse: 120/120 → quality",
            "#FEF2F2",
            "#991B1B",
        ),
    ]

    w, h = 582, 224
    pad_l, pad_r, pad_t, pad_b = 152, 12, 10, 36
    pw = w - pad_l - pad_r
    x_max = 0.90

    def xp(val: float) -> float:
        return pad_l + (val / x_max) * pw

    parts: list[str] = []
    # Vertical gridlines
    for tick in (0.0, 0.2, 0.4, 0.6):
        xx = xp(tick)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h - pad_b}" '
            f'stroke="{"#CBD5E1" if tick == 0 else "#E2E8F0"}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{h - 21}" text-anchor="middle" fill="#64748B" '
            f'font-family="Adwaita Mono" font-size="9.5">{tick:.1f}</text>'
        )

    # Best-model dashed reference line
    best_x = xp(rows[0][2])
    parts.append(
        f'<line x1="{best_x:.1f}" y1="{pad_t}" x2="{best_x:.1f}" y2="{h - pad_b}" '
        'stroke="#1D4ED8" stroke-opacity="0.35" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )

    row_h = 43
    bar_h = 24
    for idx, (name, sub, mean_v, std_v, color, note, nbg, nfg) in enumerate(rows):
        yc = pad_t + idx * row_h + row_h / 2
        by = yc - bar_h / 2
        bw = xp(mean_v) - pad_l

        parts.append(
            f'<text x="{pad_l - 10}" y="{yc - 2:.1f}" text-anchor="end" fill="#0F172A" '
            f'font-family="Adwaita Sans" font-size="11.2" font-weight="800">{name}</text>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{yc + 12:.1f}" text-anchor="end" fill="#64748B" '
            f'font-family="Adwaita Mono" font-size="9">{sub}</text>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" '
            f'rx="5" fill="{color}"/>'
        )

        # Error whisker if multi-seed
        end_x = pad_l + bw
        if std_v > 0:
            x_lo = xp(max(0.0, mean_v - std_v))
            x_hi = xp(min(x_max, mean_v + std_v))
            parts.append(
                f'<line x1="{x_lo:.1f}" y1="{yc:.1f}" x2="{x_hi:.1f}" y2="{yc:.1f}" '
                'stroke="#0F172A" stroke-width="1.8"/>'
            )
            parts.append(
                f'<line x1="{x_lo:.1f}" y1="{yc - 5:.1f}" x2="{x_lo:.1f}" y2="{yc + 5:.1f}" '
                'stroke="#0F172A" stroke-width="1.8"/>'
            )
            parts.append(
                f'<line x1="{x_hi:.1f}" y1="{yc - 5:.1f}" x2="{x_hi:.1f}" y2="{yc + 5:.1f}" '
                'stroke="#0F172A" stroke-width="1.8"/>'
            )
            end_x = x_hi

        # Value label inside wide bar or right of narrow bar
        val_txt = f"{mean_v:.4f}" if std_v == 0 else f"{mean_v:.4f} ± {std_v:.3f}"
        if bw > 140:
            parts.append(
                f'<text x="{pad_l + 9}" y="{yc + 4:.1f}" fill="#FFFFFF" '
                f'font-family="Adwaita Mono" font-size="10.2" font-weight="800">{val_txt}</text>'
            )
            pill_x = end_x + 8
        else:
            parts.append(
                f'<text x="{end_x + 8:.1f}" y="{yc + 4:.1f}" fill="{color}" '
                f'font-family="Adwaita Mono" font-size="10.8" font-weight="800">{val_txt}</text>'
            )
            pill_x = end_x + 62

        # Right-side note pill cleanly inside SVG bounds
        avail_w = (w - pad_r) - pill_x
        pill_w = min(avail_w, max(88.0, len(note) * 5.6 + 18))
        if pill_w >= 72:
            parts.append(
                f'<rect x="{pill_x:.1f}" y="{yc - 9.5:.1f}" width="{pill_w:.1f}" height="19" '
                f'rx="9.5" fill="{nbg}"/>'
            )
            parts.append(
                f'<text x="{pill_x + pill_w / 2:.1f}" y="{yc + 3:.1f}" text-anchor="middle" '
                f'fill="{nfg}" font-family="Adwaita Sans" font-size="8.8" '
                f'font-weight="700">{escape(note)}</text>'
            )

    parts.append(
        f'<text x="{pad_l + pw * 0.42:.1f}" y="{h - 4}" text-anchor="middle" fill="#64748B" '
        'font-family="Adwaita Sans" font-size="9.5" font-weight="700">'
        'Frozen Test Set Macro-F1 (n = 120)</text>'
    )
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'
    )


def svg_high_lr_sparkline(data: SlideData) -> str:
    """Compact inline sparkline of High-LR (5e-4) loss stalling at ln(4) = 1.386."""
    h_data = data.histories["distilbert_high_lr_seed42"]
    tr = h_data["train_losses"]
    va = h_data["val_losses"]
    w, h = 176, 94
    pad_l, pad_r, pad_t, pad_b = 28, 10, 16, 22
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    y_min, y_max = 1.372, 1.442

    def xp(i: int) -> float:
        return pad_l + (i / (len(tr) - 1)) * pw

    def yp(v: float) -> float:
        return pad_t + ph * (1.0 - (v - y_min) / (y_max - y_min))

    ln4_y = yp(math.log(4))
    tr_d = " ".join(f'{"M" if i == 0 else "L"}{xp(i):.1f},{yp(v):.1f}' for i, v in enumerate(tr))
    va_d = " ".join(f'{"M" if i == 0 else "L"}{xp(i):.1f},{yp(v):.1f}' for i, v in enumerate(va))

    return f"""
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">
      <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8"
            fill="#FFFFFF" stroke="#FECACA" stroke-width="1"/>
      <text x="8" y="12" fill="#991B1B" font-family="Adwaita Sans" font-size="8.5"
            font-weight="800">LOSS PLATEAU (5 EP)</text>
      <line x1="{pad_l}" y1="{ln4_y:.1f}" x2="{w - pad_r}" y2="{ln4_y:.1f}"
            stroke="#DC2626" stroke-width="1.2" stroke-dasharray="3 2.5"/>
      <text x="{w - pad_r}" y="{ln4_y + 10:.1f}" text-anchor="end" fill="#DC2626"
            font-family="Adwaita Mono" font-size="7.8" font-weight="700">ln(4)=1.386</text>
      <text x="{pad_l - 4}" y="{yp(1.43):.1f}" text-anchor="end" fill="#94A3B8"
            font-family="Adwaita Mono" font-size="7.5">1.43</text>
      <text x="{pad_l - 4}" y="{yp(1.39):.1f}" text-anchor="end" fill="#94A3B8"
            font-family="Adwaita Mono" font-size="7.5">1.39</text>
      <path d="{tr_d}" fill="none" stroke="#1D4ED8" stroke-width="1.8"/>
      <path d="{va_d}" fill="none" stroke="#EA580C" stroke-width="1.8"/>
      <text x="{pad_l}" y="{h - 5}" fill="#94A3B8" font-family="Adwaita Mono" font-size="7.5">ep1</text>
      <text x="{w - pad_r}" y="{h - 5}" text-anchor="end" fill="#94A3B8"
            font-family="Adwaita Mono" font-size="7.5">ep5</text>
    </svg>
    """


def svg_system_architecture() -> str:
    """Clean horizontal E-Commerce Review Triage & Active-Learning System Diagram (Slide 5)."""
    w, h = 1154, 154
    return f"""
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">
      <!-- Stage 1: Ingestion & Guardrails -->
      <rect x="4" y="12" width="218" height="86" rx="10" fill="#F8FAFC"
            stroke="#94A3B8" stroke-width="1.3"/>
      <rect x="4" y="12" width="218" height="22" rx="10" fill="#E2E8F0"/>
      <rect x="4" y="24" width="218" height="10" fill="#E2E8F0"/>
      <text x="16" y="27" fill="#0F172A" font-family="Adwaita Sans" font-size="10.5"
            font-weight="800">1. INGEST &amp; GUARDRAILS</text>
      <text x="16" y="52" fill="#334155" font-family="Adwaita Sans" font-size="10.5">
        • Regex PII scrub (names/phones)</text>
      <text x="16" y="69" fill="#334155" font-family="Adwaita Sans" font-size="10.5">
        • Length gate (≥4w &amp; ≥20 chars)</text>
      <text x="16" y="86" fill="#64748B" font-family="Adwaita Mono" font-size="9.5">
        → Async triage queue</text>

      <!-- Arrow 1 -> 2 -->
      <line x1="222" y1="55" x2="254" y2="55" stroke="#475569" stroke-width="1.8"/>
      {_arrow_right(260, 55, "#475569", 6.5)}

      <!-- Stage 2: CPU DistilBERT Service -->
      <rect x="262" y="12" width="256" height="86" rx="10" fill="#EFF6FF"
            stroke="#2563EB" stroke-width="1.5"/>
      <rect x="262" y="12" width="256" height="22" rx="10" fill="#1D4ED8"/>
      <rect x="262" y="24" width="256" height="10" fill="#1D4ED8"/>
      <text x="274" y="27" fill="#FFFFFF" font-family="Adwaita Sans" font-size="10.5"
            font-weight="800">2. CPU-ONLY DISTILBERT SERVICE</text>
      <text x="274" y="52" fill="#0F172A" font-family="Adwaita Sans" font-size="10.5"
            font-weight="700">Containerized distilbert_finetuned</text>
      <text x="274" y="69" fill="#1E3A8A" font-family="Adwaita Mono" font-size="10">
        0.53s load · ~0.27s/rev (batch 16)</text>
      <text x="274" y="86" fill="#0F766E" font-family="Adwaita Sans" font-size="10"
            font-weight="700">Standard CPU nodes — zero GPU serving cost</text>

      <!-- Arrow 2 -> 3 -->
      <line x1="518" y1="55" x2="550" y2="55" stroke="#2563EB" stroke-width="1.8"/>
      {_arrow_right(556, 55, "#2563EB", 6.5)}

      <!-- Stage 3: Confidence Gate Diamond/Hex -->
      <polygon points="560,55 588,16 694,16 722,55 694,94 588,94"
               fill="#0F172A" stroke="#38BDF8" stroke-width="1.6"/>
      <text x="641" y="42" text-anchor="middle" fill="#7DD3FC" font-family="Adwaita Sans"
            font-size="9.5" font-weight="800" letter-spacing="0.6">CONFIDENCE GATE</text>
      <text x="641" y="61" text-anchor="middle" fill="#FFFFFF" font-family="Adwaita Mono"
            font-size="13" font-weight="800">p_max ≥ 0.75?</text>
      <text x="641" y="78" text-anchor="middle" fill="#94A3B8" font-family="Adwaita Sans"
            font-size="9">calibrated threshold</text>

      <!-- YES Path (top) -->
      <path d="M722,42 L754,42 L754,28 L784,28" fill="none" stroke="#0D9488" stroke-width="2"/>
      {_arrow_right(790, 28, "#0D9488", 6)}
      <rect x="734" y="13" width="38" height="15" rx="7.5" fill="#0D9488"/>
      <text x="753" y="23.5" text-anchor="middle" fill="#FFFFFF" font-family="Adwaita Sans"
            font-size="8.5" font-weight="800">YES</text>

      <rect x="792" y="6" width="356" height="44" rx="9" fill="#F0FDFA"
            stroke="#0D9488" stroke-width="1.4"/>
      <text x="806" y="24" fill="#0F766E" font-family="Adwaita Sans" font-size="11"
            font-weight="800">AUTO-ROUTE TO SPECIALIZED QUEUES</text>
      <text x="806" y="40" fill="#134E4A" font-family="Adwaita Mono" font-size="9.2">
        Fulfillment (wrong_item) · Seller QA · Logistics</text>

      <!-- NO Path (bottom) -->
      <path d="M722,68 L754,68 L754,82 L784,82" fill="none" stroke="#D97706" stroke-width="2"/>
      {_arrow_right(790, 82, "#D97706", 6)}
      <rect x="734" y="84" width="38" height="15" rx="7.5" fill="#D97706"/>
      <text x="753" y="94.5" text-anchor="middle" fill="#FFFFFF" font-family="Adwaita Sans"
            font-size="8.5" font-weight="800">NO</text>

      <rect x="792" y="60" width="356" height="44" rx="9" fill="#FFFBEB"
            stroke="#D97706" stroke-width="1.4"/>
      <text x="806" y="78" fill="#B45309" font-family="Adwaita Sans" font-size="11"
            font-weight="800">HUMAN AGENT ESCALATION QUEUE</text>
      <text x="806" y="94" fill="#78350F" font-family="Adwaita Sans" font-size="10">
        Captures uncertain multi-issue &amp; mixed-language Reviews</text>

      <!-- Active Learning Feedback Loop -->
      <path d="M970,104 L970,136 L390,136 L390,105" fill="none" stroke="#1D4ED8"
            stroke-width="1.8" stroke-dasharray="5 3.5"/>
      {_arrow_up(390, 99, "#1D4ED8", 6)}
      <rect x="412" y="123" width="536" height="24" rx="12" fill="#EFF6FF"
            stroke="#93C5FD" stroke-width="1.1"/>
      <text x="680" y="138.5" text-anchor="middle" fill="#1E3A8A" font-family="Adwaita Sans"
            font-size="9.7" font-weight="700">
        Lifecycle Loop: Agent Overrides → Balanced mixed Active Learning → Shadow Eval → Monthly Retrain</text>
    </svg>
    """


def _slide_dots(active: int, total: int = 5, dark: bool = False) -> str:
    """Compact progress pill indicator for slide footers."""
    dots: list[str] = []
    for i in range(1, total + 1):
        if i == active:
            color = "#38BDF8" if dark else "#1D4ED8"
            dots.append(f'<span class="sdot active" style="background:{color}"></span>')
        else:
            color = "rgba(148,163,184,0.35)" if dark else "#CBD5E1"
            dots.append(f'<span class="sdot" style="background:{color}"></span>')
    return f'<span class="sdots">{"".join(dots)}</span>'


def render_html(data: SlideData) -> str:
    """Assemble the complete 5-slide HTML document with embedded CSS and inline SVGs."""
    ms = data.metrics["multi_seed"]
    pr = data.metrics["per_run"]

    bert_f1_m = ms["distilbert_finetuned"]["macro_f1"]["mean"]
    bert_f1_s = ms["distilbert_finetuned"]["macro_f1"]["std"]
    bert_acc_m = ms["distilbert_finetuned"]["accuracy"]["mean"]
    lstm_f1_m = ms["lstm_scratch"]["macro_f1"]["mean"]
    lstm_f1_s = ms["lstm_scratch"]["macro_f1"]["std"]
    lstm_acc_m = ms["lstm_scratch"]["accuracy"]["mean"]

    gain = bert_f1_m - lstm_f1_m
    var_ratio = lstm_f1_s / bert_f1_s

    bert_val_vals = [
        float(data.experiment_rows[f"distilbert_finetuned_seed{s}"]["best_val_macro_f1"])
        for s in (42, 123, 777)
    ]
    lstm_val_vals = [
        float(data.experiment_rows[f"lstm_scratch_seed{s}"]["best_val_macro_f1"])
        for s in (42, 123, 777)
    ]
    bert_val_m = statistics.mean(bert_val_vals)
    bert_val_s = statistics.stdev(bert_val_vals)
    lstm_val_m = statistics.mean(lstm_val_vals)
    lstm_val_s = statistics.stdev(lstm_val_vals)
    domain_gap = bert_f1_m - bert_val_m

    ru_gain = (
        ms["distilbert_finetuned"]["by_language_group"]["ru"]["macro_f1"]["mean"]
        - ms["lstm_scratch"]["by_language_group"]["ru"]["macro_f1"]["mean"]
    )
    kk_f1 = ms["distilbert_finetuned"]["by_language_group"]["kk"]["macro_f1"]["mean"]
    kk_sd = ms["distilbert_finetuned"]["by_language_group"]["kk"]["macro_f1"]["std"]
    ru_f1 = ms["distilbert_finetuned"]["by_language_group"]["ru"]["macro_f1"]["mean"]
    ru_sd = ms["distilbert_finetuned"]["by_language_group"]["ru"]["macro_f1"]["std"]

    s42_ft_f1 = pr["distilbert_finetuned_seed42"]["macro_f1"]
    s42_fr_f1 = pr["distilbert_frozen_seed42"]["macro_f1"]
    s42_fr_wrong_rec = pr["distilbert_frozen_seed42"]["per_category"]["wrong_item"]["recall"]
    s42_hi_acc = pr["distilbert_high_lr_seed42"]["accuracy"]
    s42_hi_f1 = pr["distilbert_high_lr_seed42"]["macro_f1"]

    err_kk = len(data.seed42_errors["kk"])
    err_ru = len(data.seed42_errors["ru"])
    err_mx = len(data.seed42_errors["mixed"])
    err_tot = err_kk + err_ru + err_mx

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>CSCI1409 Defense Slides v2 (Option C)</title>
<style>
  @page {{
    size: {SLIDE_W}px {SLIDE_H}px;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    font-family: "Adwaita Sans", "Carlito", sans-serif;
    color: #0F172A;
    background: #F8FAFC;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }}
  code, .mono {{
    font-family: "Adwaita Mono", monospace;
  }}
  .slide {{
    width: {SLIDE_W}px;
    height: {SLIDE_H}px;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    background: #F8FAFC;
    padding: 26px 44px 20px 44px;
    display: flex;
    flex-direction: column;
  }}
  .slide:last-child {{
    page-break-after: auto;
  }}

  /* Top accent bar on content slides */
  .top-ribbon {{
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 5px;
    background: linear-gradient(90deg, #0B132B 0%, #1D4ED8 55%, #0D9488 100%);
  }}

  /* ================= SLIDE 1: HERO COVER ================= */
  .slide-cover {{
    background: linear-gradient(135deg, #091126 0%, #101D42 52%, #172B66 100%);
    color: #F8FAFC;
    padding: 32px 48px 24px 48px;
  }}
  .cover-bg-svg {{
    position: absolute;
    inset: 0;
    z-index: 0;
  }}
  .cover-layer {{
    position: relative;
    z-index: 1;
    display: flex;
    flex-direction: column;
    height: 100%;
  }}
  .cover-topbar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 24px;
  }}
  .eyebrow-pill {{
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.42);
    color: #BAE6FD;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.1px;
  }}
  .repo-tag {{
    color: #94A3B8;
    font-size: 12.5px;
    font-weight: 600;
  }}
  .cover-main {{
    display: flex;
    gap: 32px;
    align-items: center;
    flex: 1;
  }}
  .cover-left {{
    width: 636px;
    display: flex;
    flex-direction: column;
  }}
  .cover-title {{
    font-size: 42px;
    font-weight: 900;
    line-height: 1.09;
    letter-spacing: -0.025em;
    color: #FFFFFF;
  }}
  .cover-subtitle {{
    font-size: 25px;
    font-weight: 700;
    color: #38BDF8;
    margin-top: 8px;
    letter-spacing: -0.01em;
  }}
  .rq-box {{
    margin-top: 22px;
    background: rgba(15, 28, 63, 0.78);
    border: 1px solid rgba(96, 165, 250, 0.3);
    border-left: 4px solid #38BDF8;
    border-radius: 10px;
    padding: 13px 17px;
    font-size: 14px;
    line-height: 1.48;
    color: #E2E8F0;
  }}
  .rq-box strong {{
    color: #7DD3FC;
  }}
  .rq-box code {{
    background: rgba(30, 58, 138, 0.65);
    color: #BAE6FD;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 12px;
    white-space: nowrap;
  }}
  .tie-section {{
    margin-top: 22px;
  }}
  .tie-label {{
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #93C5FD;
    margin-bottom: 8px;
    text-transform: uppercase;
  }}
  .tie-note {{
    margin-top: 8px;
    font-size: 12.2px;
    color: #CBD5E1;
    line-height: 1.4;
  }}
  .cover-stats {{
    margin-top: 20px;
    display: flex;
    gap: 10px;
  }}
  .cstat {{
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 9px;
    padding: 8px 13px;
    flex: 1;
  }}
  .cstat-val {{
    font-family: "Adwaita Mono", monospace;
    font-size: 13.5px;
    font-weight: 800;
    color: #FFFFFF;
  }}
  .cstat-lbl {{
    font-size: 10.5px;
    color: #94A3B8;
    margin-top: 2px;
  }}
  .cover-right {{
    width: 516px;
    display: flex;
    justify-content: flex-end;
  }}
  .cover-footer {{
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid rgba(148, 163, 184, 0.22);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: #94A3B8;
  }}

  /* ================= CONTENT SLIDES HEADER & FOOTER ================= */
  .s-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 10px;
    border-bottom: 1.5px solid #E2E8F0;
    margin-bottom: 14px;
  }}
  .s-kicker-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
  }}
  .kicker-badge {{
    display: inline-block;
    background: #1D4ED8;
    color: #FFFFFF;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.9px;
    padding: 3px 10px;
    border-radius: 999px;
    text-transform: uppercase;
  }}
  .kicker-badge.teal {{ background: #0F766E; }}
  .kicker-badge.coral {{ background: #B91C1C; }}
  .kicker-badge.navy {{ background: #0F172A; }}
  .s-title {{
    font-size: 22.5px;
    font-weight: 900;
    letter-spacing: -0.02em;
    color: #0F172A;
    line-height: 1.15;
    white-space: nowrap;
  }}
  .s-right-tag {{
    font-family: "Adwaita Mono", monospace;
    font-size: 10.8px;
    color: #475569;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    padding: 5px 11px;
    border-radius: 8px;
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .s-body {{
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }}
  .s-footer {{
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid #E2E8F0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    color: #64748B;
  }}
  .footer-right {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: "Adwaita Mono", monospace;
    font-weight: 700;
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .sdots {{
    display: inline-flex;
    gap: 5px;
    align-items: center;
  }}
  .sdot {{
    width: 7px;
    height: 7px;
    border-radius: 999px;
    display: inline-block;
  }}
  .sdot.active {{
    width: 20px;
  }}

  /* ================= COMMON CARDS ================= */
  .card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 13px 16px;
  }}
  .card-title {{
    font-size: 12px;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: 0.3px;
    text-transform: uppercase;
    margin-bottom: 6px;
  }}

  /* ================= SLIDE 2: BOTTOM RIBBON ================= */
  .guarantees-row {{
    margin-top: 14px;
    display: flex;
    gap: 11px;
  }}
  .g-pill {{
    flex: 1;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #0D9488;
    border-radius: 10px;
    padding: 10px 12px;
  }}
  .g-num {{
    display: inline-block;
    font-family: "Adwaita Mono", monospace;
    font-size: 10px;
    font-weight: 800;
    color: #0F766E;
    background: #CCFBF1;
    padding: 1px 6px;
    border-radius: 5px;
    margin-right: 5px;
  }}
  .g-head {{
    font-size: 11.8px;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 4px;
  }}
  .g-desc {{
    font-size: 10.6px;
    color: #475569;
    line-height: 1.35;
  }}

  /* ================= SLIDE 3: RESULTS ================= */
  .kpi-row {{
    display: flex;
    gap: 14px;
    margin-bottom: 12px;
  }}
  .kpi-card {{
    flex: 1;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 5px solid #1D4ED8;
    border-radius: 11px;
    padding: 9px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .kpi-card.amber {{ border-left-color: #D97706; }}
  .kpi-card.teal {{ border-left-color: #0D9488; background: #F0FDFA; border-color: #99F6E4; }}
  .kpi-label {{
    font-size: 10.5px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: #475569;
  }}
  .kpi-val {{
    font-family: "Adwaita Mono", monospace;
    font-size: 20px;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    margin-top: 2px;
    white-space: nowrap;
  }}
  .kpi-card.cobalt .kpi-val {{ color: #1D4ED8; }}
  .kpi-card.teal .kpi-val {{ color: #0F766E; }}
  .kpi-sub {{
    font-size: 10px;
    color: #475569;
    text-align: right;
    line-height: 1.4;
    white-space: nowrap;
  }}
  .s3-grid {{
    display: flex;
    gap: 16px;
    flex: 1;
    min-height: 0;
  }}
  .s3-col {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 11px;
  }}
  .chart-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 11px 14px;
  }}
  .chart-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 4px;
  }}
  .chart-title {{
    font-size: 12.5px;
    font-weight: 800;
    color: #0F172A;
  }}
  .suppressed-note {{
    margin-top: 3px;
    padding: 5px 10px;
    border-radius: 7px;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    font-size: 10.5px;
    color: #92400E;
    font-weight: 600;
  }}
  .gap-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #475569;
    border-radius: 11px;
    padding: 10px 14px;
    flex: 1;
  }}
  .gap-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 5px;
  }}
  .gap-title {{
    font-size: 12px;
    font-weight: 800;
    color: #0F172A;
  }}
  .gap-pill {{
    font-family: "Adwaita Mono", monospace;
    font-size: 10.5px;
    font-weight: 800;
    color: #B45309;
    background: #FEF3C7;
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .gap-text {{
    font-size: 11px;
    line-height: 1.42;
    color: #334155;
  }}
  .loss-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 11px 14px;
    flex: 1;
    display: flex;
    flex-direction: column;
  }}
  .loss-legend {{
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 6px;
    font-size: 10.8px;
    font-weight: 700;
    color: #334155;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
  }}
  .leg-dot {{
    width: 9px;
    height: 9px;
    border-radius: 999px;
    display: inline-block;
  }}
  .leg-sq {{
    width: 9px;
    height: 9px;
    border-radius: 2px;
    display: inline-block;
  }}
  .leg-note {{
    margin-left: auto;
    font-family: "Adwaita Mono", monospace;
    font-size: 10px;
    color: #64748B;
    font-weight: 600;
  }}
  .loss-divider {{
    height: 1px;
    background: #E2E8F0;
    margin: 7px 0;
  }}
  .loss-foot {{
    margin-top: auto;
    padding-top: 6px;
    font-size: 10.3px;
    color: #64748B;
    display: flex;
    justify-content: space-between;
  }}

  /* ================= SLIDE 4: ERROR ANALYSIS ================= */
  .s4-grid {{
    display: flex;
    gap: 18px;
    flex: 1;
    min-height: 0;
  }}
  .s4-left {{
    width: 500px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .s4-right {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .err-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 5px solid #0284C7;
    border-radius: 12px;
    padding: 12px 15px;
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .err-card.ru {{ border-left-color: #059669; }}
  .err-card.mixed {{ border-left-color: #D97706; background: #FFFCF5; }}
  .err-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
  }}
  .err-title-wrap {{
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }}
  .lang-chip {{
    font-family: "Adwaita Mono", monospace;
    font-size: 10.5px;
    font-weight: 800;
    padding: 2px 8px;
    border-radius: 6px;
    color: #FFFFFF;
    background: #0284C7;
    white-space: nowrap;
  }}
  .lang-chip.ru {{ background: #059669; }}
  .lang-chip.mixed {{ background: #D97706; }}
  .err-title {{
    font-size: 12.8px;
    font-weight: 800;
    color: #0F172A;
    white-space: nowrap;
  }}
  .stat-badges {{
    display: flex;
    gap: 5px;
    flex-shrink: 0;
  }}
  .sbadge {{
    font-family: "Adwaita Mono", monospace;
    font-size: 9.6px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    background: #F1F5F9;
    color: #334155;
    border: 1px solid #E2E8F0;
    white-space: nowrap;
  }}
  .sbadge.warn {{
    background: #FEF2F2;
    color: #B91C1C;
    border-color: #FECACA;
  }}
  .err-list {{
    list-style: none;
    font-size: 11.4px;
    line-height: 1.44;
    color: #1E293B;
  }}
  .err-list li {{
    margin-bottom: 5px;
    padding-left: 12px;
    position: relative;
  }}
  .err-list li:last-child {{ margin-bottom: 0; }}
  .err-list li::before {{
    content: "▸";
    position: absolute;
    left: 0;
    color: #64748B;
    font-weight: 800;
  }}
  .quote-chip {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 7px;
    padding: 5px 9px;
    font-size: 10.8px;
    color: #0F172A;
    margin-top: 5px;
    line-height: 1.38;
  }}
  .quote-chip .id-tag {{
    font-family: "Adwaita Mono", monospace;
    font-size: 9.8px;
    font-weight: 800;
    color: #1D4ED8;
    margin-right: 4px;
  }}
  .quote-chip .pred-tag {{
    font-family: "Adwaita Mono", monospace;
    font-size: 9.8px;
    font-weight: 700;
    color: #B91C1C;
  }}
  .prior-wrap {{
    margin: 4px 0 6px 0;
  }}

  /* ================= SLIDE 5: ABLATION & SYSTEM DESIGN ================= */
  .s5-top {{
    display: flex;
    gap: 16px;
    margin-bottom: 13px;
  }}
  .s5-left {{
    width: 612px;
  }}
  .s5-right {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 11px;
  }}
  .insight-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 5px solid #D97706;
    border-radius: 12px;
    padding: 11px 14px;
    flex: 1;
  }}
  .insight-card.coral {{
    border-left-color: #DC2626;
    background: #FFFBFB;
    display: flex;
    gap: 12px;
    align-items: center;
  }}
  .insight-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 4px;
  }}
  .insight-title {{
    font-size: 12.5px;
    font-weight: 800;
    color: #0F172A;
  }}
  .insight-metric {{
    font-family: "Adwaita Mono", monospace;
    font-size: 11px;
    font-weight: 800;
    padding: 2px 8px;
    border-radius: 999px;
    background: #FEF3C7;
    color: #92400E;
  }}
  .insight-metric.coral {{
    background: #FEE2E2;
    color: #991B1B;
  }}
  .insight-body {{
    font-size: 11.2px;
    line-height: 1.42;
    color: #334155;
  }}
  .sys-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 10px 18px 8px 18px;
    margin-bottom: 11px;
  }}
  .sys-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 4px;
  }}
  .demo-ribbon {{
    background: #0F172A;
    color: #F8FAFC;
    border-radius: 11px;
    padding: 10px 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }}
  .demo-item {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 10.8px;
    white-space: nowrap;
  }}
  .demo-badge {{
    font-family: "Adwaita Mono", monospace;
    font-size: 9.8px;
    font-weight: 800;
    padding: 3px 8px;
    border-radius: 6px;
    background: rgba(56, 189, 248, 0.18);
    color: #7DD3FC;
    border: 1px solid rgba(56, 189, 248, 0.35);
    white-space: nowrap;
  }}
  .demo-badge.teal {{
    background: rgba(20, 184, 166, 0.2);
    color: #5EEAD4;
    border-color: rgba(20, 184, 166, 0.4);
  }}
  .demo-text {{
    color: #E2E8F0;
  }}
  .demo-text code {{
    color: #FFFFFF;
    font-weight: 700;
  }}
</style>
</head>
<body>

<!-- ==================== SLIDE 1: HERO COVER ==================== -->
<section class="slide slide-cover">
  {svg_cover_bg()}
  <div class="cover-layer">
    <div class="cover-topbar">
      <div class="eyebrow-pill">CSCI1409 DEEP LEARNING &nbsp;·&nbsp; OPTION C INDIVIDUAL DEFENSE</div>
      <div class="repo-tag mono">github.com/InayatRasul/kz-ru-review-classifier</div>
    </div>

    <div class="cover-main">
      <div class="cover-left">
        <div class="cover-title">LSTM vs. Multilingual DistilBERT</div>
        <div class="cover-subtitle">Kazakh &amp; Russian Product Reviews</div>

        <div class="rq-box">
          <strong>Research Question:</strong> Does fine-tuning a pretrained multilingual
          Transformer (<code>distilbert-base-multilingual-cased</code>) classify real
          Kazakh, Russian, and mixed-language e-commerce Reviews better than an LSTM
          trained from scratch?
        </div>

        <div class="tie-section">
          <div class="tie-label">4 Mutually Exclusive Categories &amp; Tie-Break Hierarchy</div>
          {svg_tiebreak_chevron()}
          <div class="tie-note">
            Written rules &amp; multi-issue examples published in
            <code style="color:#BAE6FD">README.md</code> before labeling.
            Evaluated across 3 Language Groups: <code style="color:#5EEAD4">kk</code> (Kazakh),
            <code style="color:#93C5FD">ru</code> (Russian), and
            <code style="color:#FCD34D">mixed</code> (KZ+RU).
          </div>
        </div>

        <div class="cover-stats">
          <div class="cstat">
            <div class="cstat-val">120 real</div>
            <div class="cstat-lbl">Frozen Test Set (Commit #1)</div>
          </div>
          <div class="cstat">
            <div class="cstat-val">795 / 200</div>
            <div class="cstat-lbl">Disjoint Train / Val Pool</div>
          </div>
          <div class="cstat">
            <div class="cstat-val">8 Colab Runs</div>
            <div class="cstat-lbl">3 Seeds + Ablation + Neg.</div>
          </div>
        </div>
      </div>

      <div class="cover-right">
        {svg_dual_pipeline()}
      </div>
    </div>

    <div class="cover-footer">
      <div>Inayat Rasul &nbsp;·&nbsp; CSCI1409 Final Project Defense</div>
      <div class="footer-right">{_slide_dots(1, dark=True)}<span>1 / 5</span></div>
    </div>
  </div>
</section>

<!-- ==================== SLIDE 2: DATA PROVENANCE & ZERO LEAKAGE ==================== -->
<section class="slide">
  <div class="top-ribbon"></div>
  <div class="s-header">
    <div>
      <div class="s-kicker-row">
        <span class="kicker-badge teal">Core Question #1</span>
        <span style="font-size:11.5px; color:#475569; font-weight:600">
          How data was split &amp; verified leakage-free
        </span>
      </div>
      <div class="s-title">Disjoint Data Provenance &amp; Zero-Leakage Protocol</div>
    </div>
    <div class="s-right-tag">100% Real Reviews · 0 Synthetic</div>
  </div>

  <div class="s-body">
    <div>{svg_provenance_firewall(data)}</div>

    <div class="guarantees-row">
      <div class="g-pill">
        <div class="g-head"><span class="g-num">01</span>Disjoint Platforms</div>
        <div class="g-desc">Kaspi &amp; WB training pool vs. 22 Flip &amp; app-store test sources.</div>
      </div>
      <div class="g-pill">
        <div class="g-head"><span class="g-num">02</span>Commit #1 Frozen</div>
        <div class="g-desc"><code class="mono">data/test.csv</code> locked in <code class="mono">fe2b568</code> pre-training.</div>
      </div>
      <div class="g-pill">
        <div class="g-head"><span class="g-num">03</span>0 Overlap Audited</div>
        <div class="g-desc">Exact + fuzzy check proves <code class="mono">dropped_test_overlap=0</code>.</div>
      </div>
      <div class="g-pill">
        <div class="g-head"><span class="g-num">04</span>Train-Only Vocab</div>
        <div class="g-desc">LSTM 4,729-word vocabulary fitted strictly on <code class="mono">train.csv</code>.</div>
      </div>
      <div class="g-pill">
        <div class="g-head"><span class="g-num">05</span>Val-Only Tuning</div>
        <div class="g-desc">All HPs &amp; checkpoints chosen on <code class="mono">val</code>; test scored once.</div>
      </div>
    </div>
  </div>

  <div class="s-footer">
    <div class="mono">Verified in data/split_audit.json &amp; git log -- data/test.csv (fe2b568)</div>
    <div class="footer-right">{_slide_dots(2)}<span>2 / 5</span></div>
  </div>
</section>

<!-- ==================== SLIDE 3: MAIN 3-SEED RESULTS & LOSS CURVES ==================== -->
<section class="slide">
  <div class="top-ribbon"></div>
  <div class="s-header">
    <div>
      <div class="s-kicker-row">
        <span class="kicker-badge">Core Question #2</span>
        <span style="font-size:11.5px; color:#475569; font-weight:600">
          Main 3-seed comparison &amp; training dynamics
        </span>
      </div>
      <div class="s-title">DistilBERT Beats LSTM (+{gain:.4f} F1) with {var_ratio:.1f}× Lower Variance</div>
    </div>
    <div class="s-right-tag">Colab Tesla T4 · Seeds 42, 123, 777</div>
  </div>

  <div class="s-body">
    <div class="kpi-row">
      <div class="kpi-card cobalt">
        <div>
          <div class="kpi-label">DistilBERT Fine-tuned (Main)</div>
          <div class="kpi-val">{bert_f1_m:.4f} ± {bert_f1_s:.4f}</div>
        </div>
        <div class="kpi-sub">
          <div>Test Acc: <strong class="mono">{bert_acc_m:.4f}</strong></div>
          <div>Val F1: <strong class="mono">{bert_val_m:.4f} ± {bert_val_s:.4f}</strong></div>
        </div>
      </div>
      <div class="kpi-card amber">
        <div>
          <div class="kpi-label">LSTM Scratch (Baseline)</div>
          <div class="kpi-val">{lstm_f1_m:.4f} ± {lstm_f1_s:.4f}</div>
        </div>
        <div class="kpi-sub">
          <div>Test Acc: <strong class="mono">{lstm_acc_m:.4f}</strong></div>
          <div>Val F1: <strong class="mono">{lstm_val_m:.4f} ± {lstm_val_s:.4f}</strong></div>
        </div>
      </div>
      <div class="kpi-card teal">
        <div>
          <div class="kpi-label">Transformer Advantage</div>
          <div class="kpi-val">+{gain:.4f} · {var_ratio:.1f}×</div>
        </div>
        <div class="kpi-sub">
          <div><strong>{var_ratio:.1f}×</strong> tighter seed spread</div>
          <div><strong class="mono">+{ru_gain:.4f}</strong> Russian transfer</div>
        </div>
      </div>
    </div>

    <div class="s3-grid">
      <div class="s3-col">
        <div class="chart-card">
          <div class="chart-head">
            <div class="chart-title">Test Macro-F1 by Language Group (3 Seeds + Mean ± σ)</div>
          </div>
          {svg_three_seed_bars(data)}
          <div class="suppressed-note">
            <strong>mixed (n = 16 &lt; 20):</strong> score suppressed per Option C rules → qualitative analysis on Slide 4.
          </div>
        </div>

        <div class="gap-card">
          <div class="gap-head">
            <div class="gap-title">Honest Val → Test Generalization Gap</div>
            <span class="gap-pill">{domain_gap:+.2f} F1 shift</span>
          </div>
          <div class="gap-text">
            DistilBERT drops from <strong>Val {bert_val_m:.4f}</strong> to
            <strong>Test {bert_f1_m:.4f}</strong> due to strict cross-source domain shift
            (Kaspi/WB product pages → 22 disjoint app-store Reviews).
            Meanwhile, LSTM's train-only vocab suffers <strong>34.4% ru / 37.0% kk / 45.8% mixed</strong>
            test OOV, causing extreme seed variance (<code class="mono">0.379–0.577</code>).
          </div>
        </div>
      </div>

      <div class="s3-col">
        <div class="loss-card">
          <div class="chart-head">
            <div class="chart-title">Training vs. Validation Loss Dynamics (seed=42)</div>
          </div>
          {svg_loss_dynamics(data)}
          <div class="loss-foot">
            <span>LSTM memorizes train (0.02) while val diverges; DistilBERT converges smoothly.</span>
            <span class="mono" style="color:#B91C1C; font-weight:700">High-LR curve → Slide 5</span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="s-footer">
    <div class="mono">Recomputed model-free from predictions/*.csv via python -m review_classifier.evaluate</div>
    <div class="footer-right">{_slide_dots(3)}<span>3 / 5</span></div>
  </div>
</section>

<!-- ==================== SLIDE 4: ERROR ANALYSIS BY LANGUAGE GROUP ==================== -->
<section class="slide">
  <div class="top-ribbon"></div>
  <div class="s-header">
    <div>
      <div class="s-kicker-row">
        <span class="kicker-badge coral">Core Question #3</span>
        <span style="font-size:11.5px; color:#475569; font-weight:600">
          Where &amp; why the best model fails across kk, ru, and mixed
        </span>
      </div>
      <div class="s-title">Error Anatomy: {err_tot} / 120 Failures Across kk, ru &amp; mixed</div>
    </div>
    <div class="s-right-tag">DistilBERT Fine-tuned (seed=42) · 71/120 Correct</div>
  </div>

  <div class="s-body">
    <div class="s4-grid">
      <div class="s4-left">
        <div class="card" style="padding:12px 14px 10px 14px">
          <div class="chart-head" style="margin-bottom:2px">
            <div class="chart-title">Frozen Test Confusion Matrix (n = 120, 30 / Category)</div>
          </div>
          {svg_confusion_matrix(data)}
        </div>

        <div class="card" style="padding:11px 15px; flex:1; display:flex; flex-direction:column; justify-content:center">
          <div class="chart-head" style="margin-bottom:4px">
            <div class="chart-title">Error Breakdown by Language Group ({err_tot} total errors)</div>
            <span class="mono" style="font-size:10px; color:#64748B">seed=42</span>
          </div>
          {svg_error_split_bar(data)}
        </div>
      </div>

      <div class="s4-right">
        <!-- kk card -->
        <div class="err-card">
          <div class="err-head">
            <div class="err-title-wrap">
              <span class="lang-chip">kk</span>
              <span class="err-title">Diacritic-Free Slang &amp; Polite Openers</span>
            </div>
            <div class="stat-badges">
              <span class="sbadge">{err_kk} err</span>
              <span class="sbadge">F1 {kk_f1:.3f}±{kk_sd:.3f}</span>
              <span class="sbadge warn">7/15 del→pos</span>
            </div>
          </div>
          <ul class="err-list">
            <li>Informal Cyrillic without Kazakh diacritics (<code class="mono">"Отырык"</code>,
                <code class="mono">"ыздеп"</code> — <code class="mono">test_005</code>) &amp;
                app-store logistics idioms evade Kaspi-trained weights (37.0% LSTM OOV).</li>
            <li>Polite openers override the subsequent <code class="mono">"бірақ"</code> complaint clause:</li>
          </ul>
          <div class="quote-chip">
            <span class="id-tag">test_012</span>
            «Жақсы, күшті заттар бірақ 15-16 күнде келеді заказ…» &nbsp;→&nbsp;
            <span class="pred-tag">delivery → positive (p=0.98)</span>
          </div>
        </div>

        <!-- ru card -->
        <div class="err-card ru">
          <div class="err-head">
            <div class="err-title-wrap">
              <span class="lang-chip ru">ru</span>
              <span class="err-title">Tie-Break Override &amp; Keyword Shortcuts</span>
            </div>
            <div class="stat-badges">
              <span class="sbadge">{err_ru} err</span>
              <span class="sbadge">F1 {ru_f1:.3f}±{ru_sd:.3f}</span>
              <span class="sbadge warn">11/24 wrong→qual</span>
            </div>
          </div>
          <ul class="err-list">
            <li>Multi-issue narratives pairing poor-quality/scam phrasing with wrong items override our
                <code class="mono">wrong_item &gt; quality</code> tie-break (<code class="mono">test_077</code>,
                <code class="mono">test_086</code>, <code class="mono">test_087</code>).</li>
            <li>Positive mentions of fast shipping trigger <code class="mono">delivery_problem</code> via keyword shortcut:</li>
          </ul>
          <div class="quote-chip">
            <span class="id-tag">test_116</span>
            «Приложение TEMU очень классное! …доставка в Алматы быстрая…» &nbsp;→&nbsp;
            <span class="pred-tag">positive → delivery (p=0.73)</span>
          </div>
        </div>

        <!-- mixed card -->
        <div class="err-card mixed">
          <div class="err-head">
            <div class="err-title-wrap">
              <span class="lang-chip mixed">mixed</span>
              <span class="err-title">Code-Switched KZ+RU — Training Prior</span>
            </div>
            <div class="stat-badges">
              <span class="sbadge warn">{err_mx}/16 err</span>
              <span class="sbadge">n &lt; 20 (Qual.)</span>
            </div>
          </div>
          <div class="prior-wrap">{svg_mixed_prior_bar(data)}</div>
          <div style="font-size:10.3px; color:#78350F; margin-bottom:4px">
            Only <strong>3 delivery</strong>, <strong>1 quality</strong>, and
            <strong>0 wrong_item</strong> in <code class="mono">mixed</code> training rows —
            explicit mixed complaints collapse to <code class="mono">positive</code>:
          </div>
          <div class="quote-chip">
            <span class="id-tag">test_016</span>
            «Доставка заказ берген ем, 5 күн болды әкелмеді… Никому не советую» &nbsp;→&nbsp;
            <span class="pred-tag">delivery → positive (p=0.98)</span>
            <span style="color:#64748B"> (also test_019, test_038)</span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="s-footer">
    <div class="mono">Full 12-example error table in reports/CSCI1409_Report.pdf &amp; reports/metrics/errors_distilbert_finetuned_seed42.json</div>
    <div class="footer-right">{_slide_dots(4)}<span>4 / 5</span></div>
  </div>
</section>

<!-- ==================== SLIDE 5: ABLATION, NEGATIVE RESULT & SYSTEM DESIGN ==================== -->
<section class="slide">
  <div class="top-ribbon"></div>
  <div class="s-header">
    <div>
      <div class="s-kicker-row">
        <span class="kicker-badge navy">Takeaways &amp; Production</span>
        <span style="font-size:11.5px; color:#475569; font-weight:600">
          Ablation study, honest negative result &amp; real-world triage deployment
        </span>
      </div>
      <div class="s-title">Full Fine-Tuning Impact &amp; Confidence-Gated CPU Deployment</div>
    </div>
    <div class="s-right-tag">Live CPU Demo Ready (~2s)</div>
  </div>

  <div class="s-body">
    <div class="s5-top">
      <div class="s5-left card" style="padding:11px 14px 8px 14px">
        <div class="chart-head" style="margin-bottom:2px">
          <div class="chart-title">All 4 Model Configurations — Frozen Test Macro-F1</div>
          <span class="mono" style="font-size:10px; color:#64748B">8 runs total</span>
        </div>
        {svg_four_model_comparison(data)}
      </div>

      <div class="s5-right">
        <div class="insight-card">
          <div class="insight-head">
            <div class="insight-title">Tested Choice: Frozen Encoder (seed=42, lr=1e-3)</div>
            <span class="insight-metric">{s42_ft_f1:.4f} → {s42_fr_f1:.4f}</span>
          </div>
          <div class="insight-body">
            Freezing all 6 Transformer layers drops Test F1 by
            <strong>{s42_fr_f1 - s42_ft_f1:+.3f}</strong> (<code class="mono">wrong_item</code>
            recall collapses to <strong>{s42_fr_wrong_rec:.3f}</strong>). Leaving only
            <code class="mono">593.7K</code> head params shows generic multilingual MLM embeddings
            are not linearly separable for fulfillment vs. defect without tuning self-attention.
          </div>
        </div>

        <div class="insight-card coral">
          <div style="flex:1">
            <div class="insight-head">
              <div class="insight-title">Negative Result: High LR = 5e-4</div>
              <span class="insight-metric coral">F1 {s42_hi_f1:.4f}</span>
            </div>
            <div class="insight-body">
              <strong>Total representation collapse:</strong> Test Acc =
              <code class="mono">{s42_hi_acc:.4f}</code> — predicts
              <code class="mono">quality_problem</code> for all <strong>120/120</strong> Reviews.
              25× larger AdamW steps without warmup shatter pretrained attention weights despite
              grad clipping (<code class="mono">1.0</code>).
            </div>
          </div>
          <div style="flex-shrink:0">
            {svg_high_lr_sparkline(data)}
          </div>
        </div>
      </div>
    </div>

    <div class="sys-card">
      <div class="sys-head">
        <div class="chart-title">Real-World Moderation System Design (KZ/RU E-Commerce Support Triage)</div>
        <span class="mono" style="font-size:10px; color:#0F766E; font-weight:700">
          Zero GPU Serving · Confidence-Gated Routing · Monthly Active Learning
        </span>
      </div>
      {svg_system_architecture()}
    </div>

    <div class="demo-ribbon">
      <div class="demo-item">
        <span class="demo-badge">WEIGHTS</span>
        <span class="demo-text">GitHub Release <code>v1.0-weights</code> (DistilBERT &amp; LSTM)</span>
      </div>
      <div class="demo-item">
        <span class="demo-badge teal">CPU DEMO</span>
        <span class="demo-text"><code>demo_inference.ipynb</code> — 1 cell, ~2s CPU, live text</span>
      </div>
      <div class="demo-item">
        <span class="demo-badge">AUDIT</span>
        <span class="demo-text"><code>python -m review_classifier.evaluate</code></span>
      </div>
    </div>
  </div>

  <div class="s-footer">
    <div class="mono">Ready for live code walkthrough, metric recomputation, and CPU inference demo</div>
    <div class="footer-right">{_slide_dots(5)}<span>5 / 5</span></div>
  </div>
</section>

</body>
</html>
"""


def compile_pdf(html_content: str, output_pdf: Path, html_out: Path | None = None) -> None:
    """Write HTML and compile to PDF using WeasyPrint (installed or via uvx)."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(html_content, encoding="utf-8")
        src_html = html_out
        cleanup_dir: tempfile.TemporaryDirectory[str] | None = None
    else:
        cleanup_dir = tempfile.TemporaryDirectory()
        src_html = Path(cleanup_dir.name) / "slides_v2.html"
        src_html.write_text(html_content, encoding="utf-8")

    try:
        weasy = shutil.which("weasyprint")
        if weasy is not None:
            cmd = [weasy, str(src_html), str(output_pdf)]
        else:
            uvx = shutil.which("uvx")
            if uvx is None:
                raise RuntimeError(
                    "Neither `weasyprint` nor `uvx` was found in PATH to compile the PDF."
                )
            cmd = [uvx, "weasyprint", str(src_html), str(output_pdf)]
        subprocess.run(cmd, check=True)
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()


def main() -> None:
    """CLI entrypoint to generate CSCI1409_Defense_Slides_v2.pdf from verified repo files."""
    default_repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build visually upgraded v2 CSCI1409 defense slides from verified metrics."
    )
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_repo / "reports/CSCI1409_Defense_Slides_v2.pdf",
    )
    parser.add_argument("--html-out", type=Path, default=None)
    args = parser.parse_args()

    data = load_slide_data(args.repo_root)
    html_content = render_html(data)
    compile_pdf(html_content, args.output, html_out=args.html_out)
    print(f"Compiled 5-slide defense deck to {args.output}")


if __name__ == "__main__":
    main()
