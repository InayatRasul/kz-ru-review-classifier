"""Data preparation, PII scrubbing, deduplication, and zero-leakage splitting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import csv
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path
import random
import re
from typing import Any

from review_classifier.domain import CATEGORIES, LANGUAGE_GROUPS, ReviewRecord

MIN_WORDS = 4
MIN_CHARS = 20
FUZZY_JACCARD_THRESHOLD = 0.85
FUZZY_CHAR_RATIO_THRESHOLD = 0.90

_PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s\(\)]{8,}\d)")
_EMAIL_RE = re.compile(r"\b[\w.\-+]+@[\w\-]+\.[\w.\-]+\b")
_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.-]+")
_ORDER_RE = re.compile(
    r"(?i)(?:заказ|тапсырыс|order|трек|track)[\s#:№\-]*[A-Za-z0-9\-]{5,}|№\s*[A-Za-z0-9\-]{5,}"
)
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9]+")
_KEEP_TEXT_RE = re.compile(
    r"[^A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9\s.,!?;:\-()'\"«»]+"
)

CSV_COLUMNS = ("review_id", "text", "category", "language_group", "source", "group_id")


def scrub_pii(text: str) -> str:
    """Remove phone numbers, emails, handles, and order identifiers from a Review."""
    cleaned = _EMAIL_RE.sub(" ", text)
    cleaned = _HANDLE_RE.sub(" ", cleaned)
    cleaned = _ORDER_RE.sub(" ", cleaned)
    cleaned = _PHONE_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def passes_length_filter(text: str) -> bool:
    """Return True if Review has >= 4 words and >= 20 non-emoji characters."""
    stripped = _KEEP_TEXT_RE.sub(" ", text)
    compact = re.sub(r"\s+", " ", stripped).strip()
    words = _WORD_RE.findall(compact)
    return len(words) >= MIN_WORDS and len(compact) >= MIN_CHARS


def normalize_text(text: str) -> str:
    """Normalize Review text for exact/normalized duplicate detection."""
    tokens = _WORD_RE.findall(text.lower())
    return " ".join(tokens)


def is_fuzzy_duplicate(
    candidate_norm: str,
    existing_norms: Sequence[str],
    jaccard_threshold: float = FUZZY_JACCARD_THRESHOLD,
    char_ratio_threshold: float = FUZZY_CHAR_RATIO_THRESHOLD,
) -> bool:
    """Check whether normalized text is an exact or near-duplicate of any existing text."""
    cand_tokens = set(candidate_norm.split())
    for ref in existing_norms:
        if candidate_norm == ref:
            return True
        max_len = max(len(candidate_norm), len(ref))
        if abs(len(candidate_norm) - len(ref)) > max_len * (1.0 - char_ratio_threshold) + 6:
            continue
        ref_tokens = set(ref.split())
        if not cand_tokens or not ref_tokens:
            continue
        jaccard = len(cand_tokens & ref_tokens) / len(cand_tokens | ref_tokens)
        if jaccard >= jaccard_threshold:
            return True
        if jaccard >= 0.70 and SequenceMatcher(None, candidate_norm, ref).ratio() >= char_ratio_threshold:
            return True
    return False


def validate_review_fields(review: ReviewRecord) -> None:
    """Validate Category and Language Group values against domain vocabulary."""
    if review.category not in CATEGORIES:
        raise ValueError(f"Invalid category '{review.category}' for {review.review_id}")
    if review.language_group not in LANGUAGE_GROUPS:
        raise ValueError(
            f"Invalid language_group '{review.language_group}' for {review.review_id}"
        )


def prepare_frozen_test_set(
    raw_reviews: Sequence[ReviewRecord],
    min_size: int = 100,
) -> tuple[list[ReviewRecord], dict[str, Any]]:
    """Scrub, filter, deduplicate, and validate the Frozen Test Set."""
    cleaned_records: list[ReviewRecord] = []
    seen_norms: list[str] = []
    seen_exact: set[str] = set()
    dropped_short = 0
    dropped_duplicates = 0

    for item in raw_reviews:
        validate_review_fields(item)
        text = scrub_pii(item.text)
        if not passes_length_filter(text):
            dropped_short += 1
            continue
        norm = normalize_text(text)
        if norm in seen_exact or is_fuzzy_duplicate(norm, seen_norms):
            dropped_duplicates += 1
            continue
        seen_exact.add(norm)
        seen_norms.append(norm)
        cleaned_records.append(replace(item, text=text))

    if len(cleaned_records) < min_size:
        raise ValueError(
            f"Frozen Test Set has {len(cleaned_records)} valid reviews, "
            f"below minimum {min_size}."
        )

    lang_counts = Counter(r.language_group for r in cleaned_records)
    for required_lang in ("kk", "ru"):
        if lang_counts[required_lang] == 0:
            raise ValueError(
                f"Frozen Test Set must include '{required_lang}' reviews."
            )

    audit = {
        "total_input": len(raw_reviews),
        "kept": len(cleaned_records),
        "dropped_short": dropped_short,
        "dropped_duplicates": dropped_duplicates,
        "by_category": dict(Counter(r.category for r in cleaned_records)),
        "by_language_group": dict(lang_counts),
    }
    return cleaned_records, audit


def prepare_training_pool(
    raw_reviews: Sequence[ReviewRecord],
    frozen_test_set: Sequence[ReviewRecord],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[ReviewRecord], list[ReviewRecord], dict[str, Any]]:
    """Clean, deduplicate against Frozen Test Set, and group-stratified split Training Pool."""
    test_norms = [normalize_text(r.text) for r in frozen_test_set]
    test_exact = set(test_norms)

    cleaned: list[ReviewRecord] = []
    pool_norms: list[str] = []
    pool_exact: set[str] = set()
    dropped_short = 0
    dropped_test_overlap = 0
    dropped_pool_duplicates = 0

    for item in raw_reviews:
        validate_review_fields(item)
        text = scrub_pii(item.text)
        if not passes_length_filter(text):
            dropped_short += 1
            continue
        norm = normalize_text(text)
        if norm in test_exact or is_fuzzy_duplicate(norm, test_norms):
            dropped_test_overlap += 1
            continue
        if norm in pool_exact or is_fuzzy_duplicate(norm, pool_norms):
            dropped_pool_duplicates += 1
            continue
        pool_exact.add(norm)
        pool_norms.append(norm)
        cleaned.append(replace(item, text=text))

    # Group records by group_id (fallback to review_id when group_id is blank)
    groups: dict[str, list[ReviewRecord]] = defaultdict(list)
    for rec in cleaned:
        key = rec.group_id if rec.group_id else rec.review_id
        groups[key].append(rec)

    # Stratify groups by primary (category, language_group) bucket
    strata: dict[tuple[str, str], list[list[ReviewRecord]]] = defaultdict(list)
    for group_items in groups.values():
        primary_stratum = Counter(
            (r.category, r.language_group) for r in group_items
        ).most_common(1)[0][0]
        strata[primary_stratum].append(group_items)

    rng = random.Random(seed)
    train_records: list[ReviewRecord] = []
    val_records: list[ReviewRecord] = []

    for stratum_key in sorted(strata.keys()):
        stratum_groups = list(strata[stratum_key])
        rng.shuffle(stratum_groups)
        total_in_stratum = sum(len(g) for g in stratum_groups)
        target_val = max(1, round(total_in_stratum * val_ratio)) if total_in_stratum >= 2 else 0

        # Prefer smaller groups first when filling exact validation quota
        stratum_val_count = 0
        for g in stratum_groups:
            if stratum_val_count < target_val and stratum_val_count + len(g) <= target_val:
                val_records.extend(g)
                stratum_val_count += len(g)
            else:
                train_records.extend(g)

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    audit = {
        "total_input": len(raw_reviews),
        "kept_total": len(cleaned),
        "train_size": len(train_records),
        "val_size": len(val_records),
        "dropped_short": dropped_short,
        "dropped_test_overlap": dropped_test_overlap,
        "dropped_pool_duplicates": dropped_pool_duplicates,
        "train_by_category": dict(Counter(r.category for r in train_records)),
        "val_by_category": dict(Counter(r.category for r in val_records)),
        "train_by_language_group": dict(Counter(r.language_group for r in train_records)),
        "val_by_language_group": dict(Counter(r.language_group for r in val_records)),
    }
    return train_records, val_records, audit


def save_reviews_csv(records: Sequence[ReviewRecord], path: Path) -> None:
    """Write Review records to canonical CSV format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "review_id": r.review_id,
                    "text": r.text,
                    "category": r.category,
                    "language_group": r.language_group,
                    "source": r.source,
                    "group_id": r.group_id,
                }
            )


def load_reviews_csv(path: Path) -> list[ReviewRecord]:
    """Read Review records from canonical CSV format."""
    records: list[ReviewRecord] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rec = ReviewRecord(
                review_id=row["review_id"],
                text=row["text"],
                category=row["category"],
                language_group=row["language_group"],
                source=row["source"],
                group_id=row.get("group_id", ""),
            )
            validate_review_fields(rec)
            records.append(rec)
    return records


__all__ = [
    "CATEGORIES",
    "CSV_COLUMNS",
    "LANGUAGE_GROUPS",
    "ReviewRecord",
    "is_fuzzy_duplicate",
    "load_reviews_csv",
    "normalize_text",
    "passes_length_filter",
    "prepare_frozen_test_set",
    "prepare_training_pool",
    "save_reviews_csv",
    "scrub_pii",
    "validate_review_fields",
]
