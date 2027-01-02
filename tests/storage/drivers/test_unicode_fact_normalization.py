"""Regression coverage for Unicode-safe fact deduplication keys."""

import hashlib
import re
import sqlite3
import struct

import pytest

from memori._utils import generate_uniq
from memori.storage.adapters.dbapi._adapter import Adapter
from memori.storage.drivers.sqlite._driver import Entity, EntityFact
from memori.storage.migrations._sqlite import migrations


def _sqlite_store() -> tuple[sqlite3.Connection, Adapter]:
    db = sqlite3.connect(":memory:")
    db.execute("pragma foreign_keys=on")
    for steps in migrations.values():
        for step in steps:
            db.execute(step["operation"])
    return db, Adapter(lambda: db)


@pytest.mark.parametrize(
    "facts",
    [
        ["喜欢茶", "住在北京"],
        ["住在北京", "喜欢茶"],
    ],
)
def test_distinct_unicode_facts_keep_separate_rows_and_embeddings(
    facts: list[str],
) -> None:
    db, conn = _sqlite_store()
    entity_id = Entity(conn).create("unicode-entity")
    embeddings = [[1.0, 0.0], [0.0, 1.0]]

    EntityFact(conn).create(entity_id, facts, embeddings)

    rows = db.execute(
        "SELECT content, content_embedding, num_times "
        "FROM memori_entity_fact WHERE entity_id = ? ORDER BY id",
        (entity_id,),
    ).fetchall()
    assert [(content, num_times) for content, _, num_times in rows] == [
        (facts[0], 1),
        (facts[1], 1),
    ]
    assert [embedding for _, embedding, _ in rows] == [
        struct.pack("<2f", *embedding) for embedding in embeddings
    ]
    db.close()


def test_identical_unicode_facts_still_deduplicate() -> None:
    db, conn = _sqlite_store()
    entity_id = Entity(conn).create("unicode-duplicate")

    EntityFact(conn).create(entity_id, ["喜欢茶", "喜欢茶"], [[1.0], [0.0]])

    rows = db.execute(
        "SELECT content, num_times FROM memori_entity_fact WHERE entity_id = ?",
        (entity_id,),
    ).fetchall()
    assert rows == [("喜欢茶", 2)]
    db.close()


def test_unicode_facts_with_shared_ascii_suffix_stay_separate() -> None:
    db, conn = _sqlite_store()
    entity_id = Entity(conn).create("unicode-suffix")
    facts = ["喜欢茶1", "住在北京1"]

    EntityFact(conn).create(entity_id, facts, [[1.0], [0.0]])

    rows = db.execute(
        "SELECT content, num_times FROM memori_entity_fact WHERE entity_id = ? ORDER BY id",
        (entity_id,),
    ).fetchall()
    assert rows == [(facts[0], 1), (facts[1], 1)]
    db.close()


@pytest.mark.parametrize(
    "fact",
    [
        "Likes Tea!",
        "likes tea",
        " likes   tea ",
        "user_likes-tea.",
    ],
)
def test_ascii_fact_keys_match_legacy_normalization(fact: str) -> None:
    legacy_key = re.sub(r"[^a-z0-9]", "", fact.lower())

    assert (
        generate_uniq([fact]) == hashlib.sha256(legacy_key.encode("utf-8")).hexdigest()
    )


def test_unicode_fact_keys_preserve_letters_and_digits() -> None:
    facts = ["喜欢茶1", "पसंद चाय1", "يحب الشاي1", "любит чай1", "café1"]

    assert len({generate_uniq([fact]) for fact in facts}) == len(facts)


def test_unicode_fact_keys_normalize_compatibility_and_case() -> None:
    assert generate_uniq(["ＣＡＦÉ!"]) == generate_uniq(["cafe\u0301"])
