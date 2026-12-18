"""Reproducible Training Pool builder (KazSAnDRA kas-only Market + Wildberries CC0).

Guarantees zero platform overlap and zero exact/fuzzy text overlap with data/test.csv.
"""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import re
from typing import Any, cast
import zipfile

import pandas as pd
import requests
import zstandard as zstd

from review_classifier.data import (
    load_reviews_csv,
    passes_length_filter,
    prepare_training_pool,
    save_reviews_csv,
    scrub_pii,
)
from review_classifier.domain import CATEGORIES, ReviewRecord

KK_STRICT_CHARS = set("әғқңөұүһӘҒҚҢӨҰҮҺ")
KK_WORDS = {
    "жақсы", "керемет", "рахмет", "тауар", "жеткізу", "тапсырыс", "келді", "келмеді",
    "сапасы", "нашар", "ұнады", "ұнамады", "өте", "күшті", "кушти", "жаксы", "жок", "жоқ",
    "басқа", "қате", "сынып", "кешігіп", "алдым", "алмаңыздар", "өкінемін", "арзан", "қымбат",
    "тез", "жылдам", "дұрыс", "емес", "қайтару", "ақша", "заттар", "зат", "жұмыс", "істемейді",
    "бұзылған", "жыртық", "ауысып", "келеді", "болды", "болмады", "маған", "бірақ", "кітап",
    "көп", "уақытылы", "кешікті", "сапалы", "жеткізді", "өнім", "қорабы", "сынған", "жұмсақ",
}
RU_CONTENT_WORDS = {
    "товар", "товара", "товары", "доставка", "доставку", "доставки", "заказ", "заказал", "заказала",
    "качество", "размер", "цвет", "пришел", "пришёл", "пришла", "прислали", "привезли", "очень",
    "хороший", "хорошая", "хорошо", "отличный", "отличная", "отлично", "плохой", "плохое", "ужасный",
    "спасибо", "рекомендую", "сломался", "сломанный", "брак", "дефект", "быстро", "долго", "курьер",
    "деньги", "возврат", "другой", "другая", "другое", "вместо", "перепутали", "упаковка", "коробка",
    "порвана", "мятая", "задержка", "опоздал", "но", "вообще", "после", "через", "просто", "супер",
    "классный", "работает", "пришло", "недостатки", "достоинства", "советую", "продавец", "продавцу",
    "покупала", "купил", "купила", "все", "всё", "нет", "не", "только", "даже", "модель", "оригинал",
}
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]+")

# Category rules following ADR-0001 Tie-Break Hierarchy:
# wrong_item > quality_problem > delivery_problem > positive
WRONG_ITEM_RE = re.compile(
    r"(?:басқа\s*(?:түс|түсі|түсін|түсті|размер|өлшем|тауар|зат|модель|нәрсе|біреу|келді|жібер|салып|түрі)"
    r"|басқасын\s*(?:жібер|сал|кел)|түсі\s+басқа|ауысып\s+кел|ауыстырып\s+жібер"
    r"|қате\s*(?:тауар|размер|өлшем|зат|жібер|кел|сал)"
    r"|(?:суретке|суреттегі|фотоға|фотодағы|сипаттамаға|сипаттамасына|өлшемге|өлшеміне)\s*(?:сәйкес\s*(?:емес|келмей)|сай\s*емес)"
    r"|суреттегідей\s*емес|фотодағыдай\s*емес"
    r"|(?:размері|өлшемі)\s*(?:дұрыс\s*емес|сай\s*емес|сәйкес\s*емес|үлкен\s*кел|кіші\s*кел|келмеді)"
    r"|жетіспейді|толық\s*емес|болмады\s*ішінде|салынбаған"
    r"|прислали\s+(?:другой|другую|другое|не\s+то|не\s+ту|не\s+тот)"
    r"|пришел\s+(?:другой|не\s+тот)|пришла\s+(?:другая|не\s+та)|пришло\s+(?:другое|не\s+то)"
    r"|перепутали|вместо\s+[\w]+\s+при|не\s+доложили|не\s+хватает|неполный\s+комплект"
    r"|другой\s+(?:цвет|размер|товар|фасон|артикул)|не\s+соответствует\s+(?:описанию|фото|размеру))",
    re.I,
)
WRONG_FALSE_POS_RE = re.compile(r"(?:жасалынбаған|аудару\s+толық\s+емес|тым\s+кіші\s+де\s+емес)", re.I)

QUALITY_RE = re.compile(
    r"(?:сапасы\s*(?:өте\s*)?(?:нашар|төмен|жаман|жоқ|ұнамады)|сапасыз"
    r"|сынып\s+қал|сынған|сынық|істемей\s+(?:қалды|тұр)|істемейді|жұмыс\s+істемей|қосылмайды"
    r"|бұзылған|бұзылып|жыртық|жыртылып|жарамсыз|иісі\s+шығ|жаман\s+иіс"
    r"|брак|бракованн|дефект|сломал[аои]?сь|сломанн|треснул|трещина|разбит|битый"
    r"|не\s+работает|перестал[ао]?\s+работать|не\s+включается|плохое\s+качество|ужасное\s+качество"
    r"|ужасный\s+запах|сильный\s+запах|порвал[ао]?сь|рван[аыо]|протек|развалил|подделк)",
    re.I,
)
DELIVERY_RE = re.compile(
    r"(?:жеткізу\w*\s*(?:өте\s*)?(?:ұзақ|нашар|кешік|баяу|жаман|келме)"
    r"|кешігіп\s*(?:кел|жеткіз|алып)|кешікті|кешіктір|уақытынан\s*кеш|кеш\s+(?:келді|жеткіз)"
    r"|тапсырыс\w*\s*келмеді|тауар\w*\s*келмеді"
    r"|курьер\w*\s*(?:кешік|келме|нашар|жаман|хабарласпа|дөрекі|қоңырау\s*шалма)"
    r"|(?:қорабы|қорап|орамасы|қаптамасы)\s*(?:жыртыл|мыжыл|бүлін|сын|езіл|майыс|ашық)"
    r"|ұзақ\s+(?:келді|күттім|жеткіз|жүрді)"
    r"|доставк\w*\s*(?:өте\s*|очень\s*)?(?:ұзақ|кешік|долг|задерж|опозда|ужас|плох)"
    r"|долго\s+(?:шел|шёл|шла|шло|идет|идёт|везли|доставляли|ждал)"
    r"|задержка\s+доставки|опоздал[аи]?\s+с\s+доставк|не\s+привезли|не\s+доставили"
    r"|коробка\s+(?:мятая|помята|порвана|разбита|рваная)|упаковка\s+(?:порвана|мятая|рваная|повреждена|ужасная))",
    re.I,
)
NEG_GUARD_RE = re.compile(
    r"(?:нашар|жаман|сапасыз|сынып|істемей|кешігіп|кешікті|келмеді|өкінемін|ұнамады|брак|дефект|плох|ужас|слом|не\s+рекоменд|разочар|возврат|проблем|минус)",
    re.I,
)


def detect_language_group(text: str) -> str:
    """Assign Language Group (kk, ru, mixed) following GLOSSARY.md rules."""
    tokens = WORD_RE.findall(text.lower())
    kk_hits = [w for w in tokens if (any(c in KK_STRICT_CHARS for c in w) or w in KK_WORDS)]
    ru_hits = [w for w in tokens if (not any(c in KK_STRICT_CHARS for c in w) and w in RU_CONTENT_WORDS)]
    unique_kk = set(kk_hits)
    unique_ru = set(ru_hits)
    if len(unique_kk) >= 2 and len(unique_ru) >= 2:
        return "mixed"
    if len(kk_hits) >= 2 or any(c in KK_STRICT_CHARS for c in text):
        if len(unique_ru) >= 2:
            return "mixed"
        return "kk"
    return "ru"


def assign_category(text: str, rating: int, max_rating: int, allow_high_rating_complaints: bool = False) -> str | None:
    """Assign a high-confidence Category using ADR-0001 Tie-Break Hierarchy."""
    is_not_top = rating < max_rating
    has_wrong = bool(WRONG_ITEM_RE.search(text)) and not bool(WRONG_FALSE_POS_RE.search(text))
    has_qual = bool(QUALITY_RE.search(text))
    has_deliv = bool(DELIVERY_RE.search(text))

    if is_not_top or allow_high_rating_complaints:
        if has_wrong:
            return "wrong_item"
        if has_qual and is_not_top:
            return "quality_problem"
        if has_deliv:
            return "delivery_problem"
    if rating == max_rating and not (has_wrong or has_qual or has_deliv or NEG_GUARD_RE.search(text)):
        return "positive"
    return None


def mine_kazsandra_kas(kazsandra_dir: Path, per_cat_target: int = 125) -> list[ReviewRecord]:
    """Mine real Kazakh and Mixed Kaspi-only reviews from IS2AI/KazSAnDRA."""
    buckets: dict[tuple[str, str], list[ReviewRecord]] = {}
    for zip_name in ("06_sc_train_ib.zip", "09_sc_valid.zip", "10_sc_test.zip"):
        zp = kazsandra_dir / zip_name
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as zf:
            df = pd.read_csv(zf.open(zf.namelist()[0]))
        kas = df[(df["domain"] == "market") & (df["custom_id"].astype(str).str.startswith("kas"))]
        for custom_id, text_raw, label_raw in zip(
            kas["custom_id"].astype(str),
            kas["text"].astype(str),
            kas["label"].astype(int),
            strict=True,
        ):
            text = scrub_pii(text_raw)
            if not passes_length_filter(text):
                continue
            cat = assign_category(text, int(label_raw), max_rating=4, allow_high_rating_complaints=True)
            if cat is None:
                continue
            lang = detect_language_group(text)
            if lang == "ru":
                continue
            buckets.setdefault((cat, lang), []).append(
                ReviewRecord(
                    review_id=f"kaz_{custom_id}",
                    text=text,
                    category=cat,
                    language_group=lang,
                    source="IS2AI/KazSAnDRA(market:kas)",
                    group_id=f"kaz_{custom_id}",
                )
            )

    selected: list[ReviewRecord] = []
    for cat in CATEGORIES:
        kk_list = buckets.get((cat, "kk"), [])
        mx_list = buckets.get((cat, "mixed"), [])
        take_mx = mx_list[:35]
        need_kk = max(0, per_cat_target - len(take_mx))
        take_kk = kk_list[:need_kk]
        selected.extend(take_mx)
        selected.extend(take_kk)
        print(
            f"[KazSAnDRA kas] {cat:18s}: kk={len(take_kk):3d}, mixed={len(take_mx):3d} "
            f"(avail kk={len(kk_list)}, mx={len(mx_list)})",
            flush=True,
        )
    return selected


def mine_wb_feedbacks(targets_by_cat: dict[str, int], max_lines: int = 380000) -> list[ReviewRecord]:
    """Stream real Russian e-commerce reviews from nyuuzyou/wb-feedbacks (CC0-1.0)."""
    url = "https://huggingface.co/datasets/nyuuzyou/wb-feedbacks/resolve/main/feedbacks-02.json.zst"
    buckets: dict[str, list[ReviewRecord]] = {cat: [] for cat in CATEGORIES}
    seen_nm: dict[str, set[str]] = {cat: set() for cat in CATEGORIES}

    with requests.get(url, stream=True, timeout=(15, 25)) as resp:
        resp.raise_for_status()
        dctx = zstd.ZstdDecompressor()
        raw_stream: Any = resp.raw
        with dctx.stream_reader(cast(Any, raw_stream)) as reader:
            stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
            for idx, line in enumerate(stream):
                if idx >= max_lines:
                    break
                if idx > 0 and idx % 100000 == 0:
                    counts = {c: len(buckets[c]) for c in CATEGORIES}
                    print(f"[WB stream] scanned {idx} rows -> {counts}", flush=True)
                if all(len(buckets[c]) >= targets_by_cat[c] for c in CATEGORIES):
                    break
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                raw_text = str(obj.get("text") or "").strip()
                if len(raw_text) < 25 or len(raw_text) > 450:
                    continue
                rating = int(obj.get("productValuation") or 0)
                text = scrub_pii(raw_text)
                if not passes_length_filter(text):
                    continue
                cat = assign_category(text, rating, max_rating=5, allow_high_rating_complaints=False)
                if cat is None or len(buckets[cat]) >= targets_by_cat[cat]:
                    continue
                if detect_language_group(text) != "ru":
                    continue
                nm_id = str(obj.get("nmId") or idx)
                if nm_id in seen_nm[cat]:
                    continue
                seen_nm[cat].add(nm_id)
                buckets[cat].append(
                    ReviewRecord(
                        review_id=f"wb_{idx}",
                        text=text,
                        category=cat,
                        language_group="ru",
                        source="nyuuzyou/wb-feedbacks(CC0)",
                        group_id=f"wb_nm_{nm_id}",
                    )
                )

    selected: list[ReviewRecord] = []
    for cat in CATEGORIES:
        selected.extend(buckets[cat])
        print(f"[WB feedbacks]  {cat:18s}: ru={len(buckets[cat]):3d} (target {targets_by_cat[cat]})", flush=True)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 800/200 Training Pool with zero test leakage.")
    parser.add_argument("--kazsandra-dir", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    frozen_test = load_reviews_csv(args.test_csv)
    kaz_rows = mine_kazsandra_kas(args.kazsandra_dir, per_cat_target=125)
    kaz_counts = Counter(r.category for r in kaz_rows)

    # Request +10 buffer per category so post-dedup count reaches 250/class (1,000 total)
    wb_targets = {cat: max(125, 255 - kaz_counts[cat]) for cat in CATEGORIES}
    wb_rows = mine_wb_feedbacks(wb_targets)

    wb_by_cat: dict[str, list[ReviewRecord]] = {c: [] for c in CATEGORIES}
    for r in wb_rows:
        wb_by_cat[r.category].append(r)

    combined: list[ReviewRecord] = list(kaz_rows)
    for cat in CATEGORIES:
        need_ru = max(0, 250 - kaz_counts[cat])
        combined.extend(wb_by_cat[cat][:need_ru])

    train_rows, val_rows, audit = prepare_training_pool(
        combined, frozen_test, val_ratio=0.2, seed=args.seed
    )
    save_reviews_csv(train_rows, args.output_dir / "train.csv")
    save_reviews_csv(val_rows, args.output_dir / "val.csv")
    (args.output_dir / "split_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== SPLIT AUDIT ===")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
