r"""
 __  __                           _
|  \/  | ___ _ __ ___   ___  _ __(_)
| |\/| |/ _ \ '_ ` _ \ / _ \ '__| |
| |  | |  __/ | | | | | (_) | |  | |
|_|  |_|\___|_| |_| |_|\___/|_|  |_|
                  perfectam memoriam
                       memorilabs.ai
"""

from datetime import datetime, timedelta, timezone

import pytest

from memori.search import FactCandidate, search_facts
from memori.search._recency import recency_weight

# Fixed offset reference anchored to "now" so end-to-end search_facts tests
# exercise the same clock the ranker reads.
NOW = datetime.now(timezone.utc).replace(microsecond=0)


def _ts(days_ago: float) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


def test_recency_weight_disabled_when_half_life_is_zero():
    assert recency_weight(_ts(365), half_life_days=0, now=NOW) == 1.0


def test_recency_weight_disabled_when_half_life_is_negative():
    assert recency_weight(_ts(365), half_life_days=-30, now=NOW) == 1.0


@pytest.mark.parametrize("value", [None, "", "not-a-date", 42, object()])
def test_recency_weight_returns_one_for_unusable_timestamps(value):
    assert recency_weight(value, half_life_days=30, now=NOW) == 1.0


def test_recency_weight_halves_at_one_half_life():
    weight = recency_weight(_ts(30), half_life_days=30, now=NOW)
    assert weight == pytest.approx(0.5, rel=1e-6)


def test_recency_weight_quarters_at_two_half_lives():
    weight = recency_weight(_ts(60), half_life_days=30, now=NOW)
    assert weight == pytest.approx(0.25, rel=1e-6)


def test_recency_weight_is_monotonic_over_age():
    recent = recency_weight(_ts(1), half_life_days=30, now=NOW)
    older = recency_weight(_ts(10), half_life_days=30, now=NOW)
    oldest = recency_weight(_ts(100), half_life_days=30, now=NOW)
    assert 0.0 < oldest < older < recent <= 1.0


def test_recency_weight_handles_naive_timestamps_as_utc():
    naive = (NOW - timedelta(days=30)).replace(tzinfo=None).isoformat(sep=" ")
    weight = recency_weight(naive, half_life_days=30, now=NOW)
    assert weight == pytest.approx(0.5, rel=1e-6)


def test_recency_weight_handles_z_suffix_timestamps():
    zulu = (NOW - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    weight = recency_weight(zulu, half_life_days=30, now=NOW)
    assert weight == pytest.approx(0.5, rel=1e-6)


def test_recency_weight_handles_datetime_objects():
    weight = recency_weight(NOW - timedelta(days=30), half_life_days=30, now=NOW)
    assert weight == pytest.approx(0.5, rel=1e-6)


def test_recency_weight_ignores_future_timestamps():
    assert recency_weight(_ts(-5), half_life_days=30, now=NOW) == 1.0


def test_recency_weight_leaves_ordering_unchanged_without_decay():
    candidates = [
        FactCandidate(
            id=1, content="Older but stronger", score=0.9, date_created=_ts(200)
        ),
        FactCandidate(id=2, content="Newer but weaker", score=0.8, date_created=_ts(1)),
    ]

    result = search_facts(candidates=candidates, limit=2)

    assert [row.id for row in result] == [1, 2]


def test_recency_decay_promotes_recent_fact_over_stale_one():
    candidates = [
        FactCandidate(
            id=1, content="User lives in Seattle", score=0.9, date_created=_ts(200)
        ),
        FactCandidate(
            id=2, content="User moved to New York", score=0.8, date_created=_ts(1)
        ),
    ]

    result = search_facts(
        candidates=candidates,
        limit=2,
        temporal_decay_half_life_days=30,
    )

    assert [row.id for row in result] == [2, 1]


def test_recency_decay_scales_rank_score_without_touching_similarity():
    candidates = [
        FactCandidate(id=1, content="Fact one", score=0.9, date_created=_ts(30)),
        FactCandidate(id=2, content="Fact two", score=0.9, date_created=_ts(0)),
    ]

    baseline = search_facts(candidates=candidates, limit=2)
    decayed = search_facts(
        candidates=candidates,
        limit=2,
        temporal_decay_half_life_days=30,
    )

    baseline_by_id = {row.id: row for row in baseline}
    decayed_by_id = {row.id: row for row in decayed}

    # Similarity is untouched; only the fused rank score is decayed, and the
    # 30-day-old fact decays to roughly half of its baseline rank score.
    assert decayed_by_id[1].similarity == pytest.approx(baseline_by_id[1].similarity)
    assert decayed_by_id[1].rank_score == pytest.approx(
        baseline_by_id[1].rank_score * 0.5, rel=1e-2
    )
    # The freshly created fact contributes no decay.
    assert decayed_by_id[2].rank_score == pytest.approx(
        baseline_by_id[2].rank_score, rel=1e-2
    )


def test_recency_decay_applies_to_db_backed_search(mocker):
    mock_driver = mocker.MagicMock()
    mock_driver.get_embeddings.return_value = [
        {"id": 1, "content_embedding": [1.0, 0.0, 0.0]},
        {"id": 2, "content_embedding": [0.9, 0.1, 0.0]},
    ]
    mock_driver.get_facts_by_ids.return_value = [
        {"id": 1, "content": "Stale fact", "date_created": _ts(365)},
        {"id": 2, "content": "Fresh fact", "date_created": _ts(0.5)},
    ]

    result = search_facts(
        mock_driver,
        42,
        [1.0, 0.0, 0.0],
        limit=2,
        embeddings_limit=100,
        temporal_decay_half_life_days=30,
    )

    assert [row.id for row in result] == [2, 1]


@pytest.mark.parametrize("value", [True, False, [], {}, 0j, b"30"])
def test_recency_weight_rejects_non_numeric_half_life_types(value):
    # bools and containers must not be coerced into a half-life.
    assert recency_weight(_ts(10), half_life_days=value, now=NOW) == 1.0


def test_decay_enabled_flags():
    from memori.search._recency import decay_enabled

    assert decay_enabled(30) is True
    assert decay_enabled("30") is True
    assert decay_enabled(0) is False
    assert decay_enabled(-1) is False
    assert decay_enabled(None) is False
    assert decay_enabled(float("nan")) is False
    assert decay_enabled(float("inf")) is False
    assert decay_enabled(True) is False
