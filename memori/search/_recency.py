r"""
 __  __                           _
|  \/  | ___ _ __ ___   ___  _ __(_)
| |\/| |/ _ \ '_ ` _ \ / _ \ '__| |
| |  | |  __/ | | | | | (_) | |  | |
|_|  |_|\___|_| |_| |_|\___/|_|  |_|
                  perfectam memoriam
                       memorilabs.ai
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

_MIN_HALF_LIFE_DAYS = 0.0


def _parse_timestamp(value: object) -> datetime | None:
    if value is None:
        return None

    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = f"{raw[:-1]}+00:00"
        try:
            moment = datetime.fromisoformat(raw)
        except ValueError:
            return None
    else:
        return None

    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _coerce_half_life(value: object) -> float | None:
    """Normalize a user-supplied half-life to a float, or ``None`` if unusable."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        half_life = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(half_life):
        return None
    return half_life


def decay_enabled(half_life_days: object) -> bool:
    """True when recency decay should participate in ranking."""
    half_life = _coerce_half_life(half_life_days)
    if half_life is None:
        return False
    return half_life > _MIN_HALF_LIFE_DAYS


def recency_weight(
    date_created: object,
    *,
    half_life_days: float,
    now: datetime | None = None,
) -> float:
    """Exponential recency multiplier in ``(0, 1]`` for a fact timestamp.

    The multiplier follows ``exp(-lambda * delta_days)`` with
    ``lambda = ln(2) / half_life_days``, so a fact that is ``half_life_days``
    old is weighted ``0.5``, two half-lives ``0.25``, and so on.

    A non-positive or unparsable half-life (and any timestamp that cannot be
    parsed, including future timestamps) yields ``1.0`` so ranking behavior is
    unchanged unless recency decay is explicitly enabled.
    """
    half_life = _coerce_half_life(half_life_days)
    if half_life is None or half_life <= _MIN_HALF_LIFE_DAYS:
        return 1.0

    moment = _parse_timestamp(date_created)
    if moment is None:
        return 1.0

    reference = now or datetime.now(timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    reference = reference.astimezone(timezone.utc)

    age_days = (reference - moment).total_seconds() / 86400.0
    if age_days <= 0:
        return 1.0

    decay_rate = math.log(2) / half_life
    return math.exp(-decay_rate * age_days)
