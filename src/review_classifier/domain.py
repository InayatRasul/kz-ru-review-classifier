"""Domain constants and canonical types matching GLOSSARY.md and ADR-0001."""

from __future__ import annotations

from dataclasses import dataclass

CATEGORIES: tuple[str, ...] = (
    "delivery_problem",
    "quality_problem",
    "wrong_item",
    "positive",
)

LANGUAGE_GROUPS: tuple[str, ...] = ("kk", "ru", "mixed")

TIE_BREAK_PRIORITY: tuple[str, ...] = (
    "wrong_item",
    "quality_problem",
    "delivery_problem",
    "positive",
)

CATEGORY_TO_ID: dict[str, int] = {cat: idx for idx, cat in enumerate(CATEGORIES)}
ID_TO_CATEGORY: dict[int, str] = {idx: cat for idx, cat in enumerate(CATEGORIES)}


@dataclass(frozen=True)
class ReviewRecord:
    """Single real customer Review with canonical fields."""

    review_id: str
    text: str
    category: str
    language_group: str
    source: str
    group_id: str = ""
