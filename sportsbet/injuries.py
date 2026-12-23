"""Live injury reports (ESPN's public JSON feed) + helpers to match them to our players."""
from __future__ import annotations

import re
import unicodedata

import pandas as pd
import requests

from .config import RAW, REPORTS, TODAY

URL = "https://site.api.espn.com/apis/site/v2/sports/{}/injuries"
PATHS = {"nba": "basketball/nba", "nfl": "football/nfl"}
# ESPN abbreviation -> the abbreviation our stats sources use
TEAM_FIX = {
    "nba": {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"},
    "nfl": {"LAR": "LA", "WSH": "WAS"},
}
# Designations that mean "will not play" -> player removed from picks
OUT = {"Out", "Doubtful", "Injured Reserve", "Suspension", "Suspended", "PUP", "NFI", "Not With Team"}


def norm(name: str) -> str:
    """'Luka Dončić' / 'Kelly Oubre Jr.' -> 'luka doncic' / 'kelly oubre'"""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def _designation(status: str, comment: str) -> str:
    """ESPN NBA uses 'Day-To-Day' for everything short of Out; the blurb has the real tag."""
    if status != "Day-To-Day":
        return status
    c = (comment or "").lower()
    for pat, tag in ((r"ruled out|won't play|will not play|will miss|out for|is out", "Out"),
                     (r"doubtful", "Doubtful"), (r"questionable", "Questionable"),
                     (r"probable|expected to play|will play|available", "Probable")):
        if re.search(pat, c):
            return tag
    return "Questionable"  # unknown day-to-day: treat as a game-time decision


def fetch(sport: str) -> pd.DataFrame:
    """Download today's injury report, save a copy, and return it."""
    r = requests.get(URL.format(PATHS[sport]), timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    rows = []
    for team in r.json().get("injuries", []):
        for i in team.get("injuries", []):
            a = i.get("athlete", {})
            status = i.get("status", "")
            if status == "Active":
                continue
            abbr = a.get("team", {}).get("abbreviation", "")
            rows.append({
                "player": a.get("displayName", ""), "key": norm(a.get("displayName", "")),
                "team": TEAM_FIX[sport].get(abbr, abbr), "position": a.get("position", {}).get("abbreviation", ""),
                "status": status, "designation": _designation(status, i.get("shortComment", "")),
                "comment": i.get("shortComment", ""), "updated": i.get("date", ""),
                "return_date": i.get("details", {}).get("returnDate", ""),
            })
    df = pd.DataFrame(rows, columns=["player", "key", "team", "position", "status", "designation", "comment",
                                     "updated", "return_date"])
    df["out"] = df["designation"].isin(OUT)
    df.to_parquet(RAW / f"{sport}_injuries_live.parquet")
    df.to_csv(REPORTS / f"{sport}_injuries_{TODAY.isoformat()}.csv", index=False)
    return df


def load_or_fetch(sport: str) -> pd.DataFrame:
    try:
        df = fetch(sport)
        print(f"  injury report: {df['out'].sum()} out, {(~df['out']).sum()} questionable/probable ({sport.upper()})")
        return df
    except Exception as e:  # noqa: BLE001 - offline etc.: fall back to the last saved copy
        path = RAW / f"{sport}_injuries_live.parquet"
        print(f"  WARNING: could not download {sport.upper()} injuries ({type(e).__name__}); "
              f"{'using last saved copy' if path.exists() else 'no injury filter applied'}")
        return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["key", "team", "designation", "out"])


def tag(df_names: pd.Series, inj: pd.DataFrame) -> pd.Series:
    """Map player names to their injury designation ('' if healthy)."""
    lookup = inj.drop_duplicates("key").set_index("key")["designation"]
    return df_names.map(norm).map(lookup).fillna("")
