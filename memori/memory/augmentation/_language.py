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

AUTO_LANGUAGE = "auto"

# Explicit "use the service default" sentinels, all case-insensitive.
_DEFAULT_SENTINELS = frozenset({AUTO_LANGUAGE, "", "none", "null", "default"})


def normalize_language(value: object) -> str | None:
    """Normalize an extraction language hint to an ISO 639-1 code.

    Returns ``None`` when no hint should be sent, which preserves the existing
    English-extraction behavior. ``None``, ``"auto"``, and the other default
    sentinels therefore all resolve to ``None``.

    Raises:
        TypeError: the value is not a string or ``None``.
        ValueError: the value is not a two-letter ISO 639-1 code.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("extraction_language must be a string or None")

    candidate = value.strip().lower()
    if candidate in _DEFAULT_SENTINELS:
        return None

    if len(candidate) != 2 or not candidate.isalpha() or not candidate.isascii():
        raise ValueError(
            "extraction_language must be a two-letter ISO 639-1 code "
            f"(e.g. 'sv', 'de', 'ja'), 'auto', or None; got {value!r}"
        )

    return candidate
