"""Paths and season settings shared across the project."""
import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Generated files live OUTSIDE ~/Documents: iCloud Drive evicts/locks files in Documents,
# which hangs reads and corrupted a parquet file. Override with SPORTSBET_HOME if you like.
DATA = Path(os.environ.get("SPORTSBET_HOME", Path.home() / ".sportsbet"))
RAW = DATA / "raw"
MODELS = DATA / "models"
REPORTS = DATA / "reports"
for _d in (RAW, MODELS, REPORTS):
    _d.mkdir(parents=True, exist_ok=True)

TODAY = date.today()

# NBA seasons start in October. "2026-27" style strings.
_nba_start = TODAY.year if TODAY.month >= 10 else TODAY.year - 1
NBA_CURRENT = f"{_nba_start}-{str(_nba_start + 1)[-2:]}"
# Player-vs-defender matchup data starts in 2017-18.
NBA_SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2017, _nba_start + 1)]

# NFL seasons start in September; January/February games belong to the prior season.
NFL_CURRENT = TODAY.year if TODAY.month >= 9 else TODAY.year - 1
NFL_SEASONS = list(range(2012, NFL_CURRENT + 1))

# Payout used for ROI math when no odds are supplied (-110).
STD_ODDS = -110
