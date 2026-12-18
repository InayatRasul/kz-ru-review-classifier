from __future__ import annotations

from pathlib import Path
import pytest

from review_classifier.data import (
    ReviewRecord,
    load_reviews_csv,
    passes_length_filter,
    prepare_frozen_test_set,
    prepare_training_pool,
    save_reviews_csv,
    scrub_pii,
)


def test_length_filter_rejects_short_and_emoji_padded_reviews() -> None:
    assert not passes_length_filter("Жақсы")
    assert not passes_length_filter("Ок супер товар 🔥🔥🔥🔥")
    assert not passes_length_filter("Три слова коротко")
    assert passes_length_filter("Доставка очень долгая, ждал неделю")
    assert passes_length_filter("Тауар өте сапалы, уақытылы келді!")


def test_scrub_pii_removes_phones_emails_handles_and_order_numbers() -> None:
    raw = (
        "Заказ № 987654321 от @ivan_petrov, звоните +7 (701) 555-12-34 "
        "или пишите user.name@mail.kz, товар сломан!"
    )
    cleaned = scrub_pii(raw)
    assert "987654321" not in cleaned
    assert "@ivan_petrov" not in cleaned
    assert "701" not in cleaned
    assert "555-12-34" not in cleaned
    assert "user.name@mail.kz" not in cleaned
    assert "товар сломан" in cleaned


def test_prepare_frozen_test_set_enforces_minimum_size_and_required_languages() -> None:
    too_small = [
        ReviewRecord(
            review_id=f"t{i}",
            text=f"Отличный качественный товар номер {i}, всем советую брать",
            category="positive",
            language_group="ru" if i % 2 == 0 else "kk",
            source="flip.kz",
        )
        for i in range(10)
    ]
    with pytest.raises(ValueError, match="minimum"):
        prepare_frozen_test_set(too_small, min_size=100)

    only_ru_texts = [
        "Пылесос отлично собирает пыль и работает довольно тихо в квартире",
        "Куртка теплая и легкая, швы ровные, нитки нигде не торчат вообще",
        "Чайник закипает быстро, запаха пластика при первом кипячении не было",
        "Наушники держат заряд двое суток, микрофон передает голос очень чисто",
        "Сковорода тяжелая с хорошим антипригарным покрытием, еда не пригорает",
        "Рюкзак вместительный, молнии крепкие, ноутбук пятнадцать дюймов помещается",
        "Кофемолка измельчает зерна равномерно, корпус сделан из прочного металла",
        "Фен сушит волосы за пять минут, перегрева корпуса вообще не заметила",
        "Кроссовки удобные для бега, подошва мягкая, нога внутри не устает",
        "Настольная лампа светит ярко и равномерно, яркость плавно регулируется",
        "Термос держит кипяток почти сутки, крышка закрывается герметично плотно",
        "Клавиатура нажимается приятно и мягко, подсветка клавиш не режет глаза",
    ]
    only_ru = [
        ReviewRecord(
            review_id=f"r{i}",
            text=txt,
            category="positive",
            language_group="ru",
            source="flip.kz",
        )
        for i, txt in enumerate(only_ru_texts)
    ]
    with pytest.raises(ValueError, match="kk"):
        prepare_frozen_test_set(only_ru, min_size=10)


def test_prepare_training_pool_blocks_exact_and_fuzzy_test_leakage_and_keeps_groups_together() -> None:
    frozen_test = [
        ReviewRecord(
            review_id="test_1",
            text="Заказывал черный цвет, но прислали абсолютно другой синий размер",
            category="wrong_item",
            language_group="ru",
            source="flip.kz",
        ),
        ReviewRecord(
            review_id="test_2",
            text="Тапсырыс бір апта кешігіп келді, курьер мүлде хабарласпады",
            category="delivery_problem",
            language_group="kk",
            source="flip.kz",
        ),
    ]

    pool: list[ReviewRecord] = [
        # Exact duplicate of test_1 (must be dropped)
        ReviewRecord(
            review_id="leak_exact",
            text="Заказывал черный цвет, но прислали абсолютно другой синий размер",
            category="wrong_item",
            language_group="ru",
            source="wb",
        ),
        # Fuzzy near-duplicate of test_2 with one extra word (must be dropped)
        ReviewRecord(
            review_id="leak_fuzzy",
            text="Тапсырыс бір апта кешігіп келді, ал курьер мүлде хабарласпады",
            category="delivery_problem",
            language_group="kk",
            source="kazsandra",
        ),
    ]

    # Distinct vocabularies per record so real diversity is preserved while author_shared stays intact
    nouns = [
        "пылесос", "чайник", "рюкзак", "куртка", "наушники", "блендер", "термос", "утюг",
        "лампа", "кроссовки", "сковорода", "кофемолка", "миксер", "тостер", "клавиатура", "мышка",
        "часы", "колонка", "монитор", "чехол", "книга", "плед", "подушка", "бутылка",
        "шарф", "шапка", "перчатки", "сумка", "ремень", "кошелек", "фонарик", "штатив",
        "зарядка", "кабель", "роутер", "вентилятор", "обогреватель", "увлажнитель", "весы", "фен",
    ]
    details = [
        "приехал в Алматы", "покупала на подарок", "заказал для офиса", "используем дома",
        "взяли для поездки", "оформил вечером", "получил на пункте", "доставили утром",
    ]
    cities = ["Алматы", "Астана", "Шымкент", "Караганда", "Актобе", "Тараз", "Павлодар", "Атырау"]
    adjs = ["красный", "синий", "зеленый", "белый", "серый"]
    cats = ("delivery_problem", "quality_problem", "wrong_item", "positive")
    langs = ("kk", "ru")
    idx = 0
    for cat in cats:
        for lang in langs:
            for k in range(5):
                gid = "author_shared" if (cat == "positive" and lang == "ru" and k in (0, 1)) else f"g_{idx}"
                noun = nouns[idx]
                detail = details[idx % len(details)]
                city = cities[(idx * 3) % len(cities)]
                adj = adjs[k]
                pool.append(
                    ReviewRecord(
                        review_id=f"p_{idx}",
                        text=f"Купил {adj} {noun} в городе {city}, {detail}, модель номер {idx * 17 + 3}",
                        category=cat,
                        language_group=lang,
                        source="wb" if lang == "ru" else "kazsandra",
                        group_id=gid,
                    )
                )
                idx += 1

    train, val, audit = prepare_training_pool(
        pool, frozen_test, val_ratio=0.2, seed=42
    )

    all_ids = {r.review_id for r in train} | {r.review_id for r in val}
    assert "leak_exact" not in all_ids
    assert "leak_fuzzy" not in all_ids
    assert audit["dropped_test_overlap"] == 2
    assert len(train) + len(val) == 40
    assert len(val) == 8

    # Shared author group must not span train and val
    train_groups = {r.group_id for r in train}
    val_groups = {r.group_id for r in val}
    assert "author_shared" not in (train_groups & val_groups)

    # Every category should appear in both train and val
    assert {r.category for r in val} == set(cats)
    assert {r.category for r in train} == set(cats)


def test_reviews_csv_round_trip(tmp_path: Path) -> None:
    records = [
        ReviewRecord(
            review_id="r1",
            text="Товар жақсы, но доставка кешігіп келді үш күнге",
            category="delivery_problem",
            language_group="mixed",
            source="technodom.kz",
            group_id="u1",
        )
    ]
    csv_path = tmp_path / "reviews.csv"
    save_reviews_csv(records, csv_path)
    loaded = load_reviews_csv(csv_path)
    assert loaded == records

