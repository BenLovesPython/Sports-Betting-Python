"""Bundle the latest picks into a small dataset and push it to the repo's `data` branch.

The Streamlit Cloud app (view-only) downloads this bundle, so the heavy work
(stats.nba.com scraping, training) stays on your Mac.
The `data` branch is replaced on every publish, so repo history doesn't grow.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import common as C
from .config import DATA, NBA_CURRENT, NFL_CURRENT, REPORTS, ROOT

PUB = DATA / "publish"
BRANCH = "data"
KINDS = ("props", "teams", "injuries")


def _latest(pattern):
    files = sorted(REPORTS.glob(pattern))
    return files[-1] if files else None


def build():
    from . import nba, nfl

    out = PUB / "files"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": [], "loss": {},
                "nba_season": NBA_CURRENT, "nfl_season": NFL_CURRENT}

    def add(name):
        manifest["files"].append(name)

    for s in ("nba", "nfl"):
        for kind in KINDS:
            f = _latest(f"{s}_{kind}_*.csv")
            if f:
                shutil.copy(f, out / f"{s}_{kind}.csv")
                add(f"{s}_{kind}.csv")
        for name in (f"{s}_backtest.csv", f"{s}_accuracy.csv"):
            if (REPORTS / name).exists():
                shutil.copy(REPORTS / name, out / name)
                add(name)
        # Residual distributions = everything the app needs to re-score a custom line.
        try:
            bundle = C.load(s)
        except FileNotFoundError:
            continue
        np.savez_compressed(out / f"{s}_resid.npz", **{k: m.resid for k, m in bundle.items()})
        manifest["loss"][s] = {k: m.loss for k, m in bundle.items()}
        add(f"{s}_resid.npz")

    # Slim game logs: the whole current season + full history of anyone in today's picks.
    props = pd.read_csv(out / "nba_props.csv") if (out / "nba_props.csv").exists() else None
    if props is not None:
        p, _, _ = nba._prep_logs()
        names = set(props["PLAYER_NAME"])
        cols = ["PLAYER_ID", "PLAYER_NAME", "TEAM", "OPP", "POS", "HOME", "SEASON", "GAME_ID", "GAME_DATE", "date",
                "MATCHUP", "MIN"] + nba.TARGETS
        p[(p["SEASON"] == NBA_CURRENT) | p["PLAYER_NAME"].isin(names)][cols].to_parquet(out / "nba_logs.parquet")
        add("nba_logs.parquet")
        ids = set(p.loc[p["PLAYER_NAME"].isin(names), "PLAYER_ID"])
        m = nba._load("matchups")
        m[m["OFF_PLAYER_ID"].isin(ids)][["OFF_PLAYER_ID", "DEF_PLAYER_ID", "DEF_PLAYER_NAME", "GP", "PARTIAL_POSS",
                                         "PLAYER_PTS", "MATCHUP_FGM", "MATCHUP_FGA"]].to_parquet(out / "nba_matchups.parquet")
        add("nba_matchups.parquet")
    props = pd.read_csv(out / "nfl_props.csv") if (out / "nfl_props.csv").exists() else None
    if props is not None:
        ps, _ = nfl._prep()
        names = set(props["PLAYER_NAME"])
        cols = ["player_id", "player_display_name", "team", "opponent_team", "position", "season", "week", "game_id",
                "date", "home", "targets", "target_share", "carry_share"] + list(nfl.TARGETS) + ["fantasy_points_ppr", "receiving_tds", "rushing_tds"]
        cols = list(dict.fromkeys(cols))
        ps[(ps["season"] == NFL_CURRENT) | ps["player_display_name"].isin(names)][cols].to_parquet(out / "nfl_logs.parquet")
        add("nfl_logs.parquet")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"  built publish bundle: {len(manifest['files'])} files, {size:.1f} MB")
    return out


def _git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def push(out):
    remote = _git("remote", "get-url", "origin", cwd=ROOT)
    repo = PUB / "repo"
    shutil.rmtree(repo, ignore_errors=True)  # fresh single-commit branch every time
    shutil.copytree(out, repo)
    (repo / "README.md").write_text("Auto-generated picks bundle for the Edge Finder dashboard. Replaced on every publish.\n")
    _git("init", "-q", "-b", BRANCH, cwd=repo)
    _git("add", "-A", cwd=repo)
    _git("-c", "user.name=Edge Finder publisher", "-c", "user.email=noreply@users.noreply.github.com",
         "commit", "-q", "-m", f"Picks bundle {datetime.now():%Y-%m-%d %H:%M}", cwd=repo)
    _git("push", "-q", "-f", remote, f"{BRANCH}:{BRANCH}", cwd=repo)
    print(f"  pushed bundle to {remote} (branch '{BRANCH}')")


def publish():
    push(build())
