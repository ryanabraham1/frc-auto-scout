"""Which seasons Auto-Scout accepts. Adding a season's plugin and field file is enough: the bridge,
the API and the dashboard all read the list from here."""
from __future__ import annotations

import re

from . import config, games

SUPPORTED_YEARS: list[int] = sorted(y for y in games.REGISTRY if (config.FIELDS_DIR / f"{y}.yaml").exists())
_YEAR = "|".join(map(str, SUPPORTED_YEARS))
EVENT = re.compile(rf"(?:{_YEAR})[a-z0-9]+\Z")
MATCH = re.compile(rf"(?:{_YEAR})[a-z0-9]+_(?:qm[1-9][0-9]*|(?:ef|qf|sf|f)[1-9][0-9]*m[1-9][0-9]*)\Z")


def names() -> str:
    """'2025 and 2026', '2025, 2026 and 2027'."""
    *rest, last = map(str, SUPPORTED_YEARS)
    return f"{', '.join(rest)} and {last}" if rest else last
