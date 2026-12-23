"""NBA: scrape stats.nba.com, build features, train, backtest, find outliers."""
from __future__ import annotations

import time
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

from . import common as C
from . import injuries as INJ
from .config import NBA_CURRENT, NBA_SEASONS, RAW, REPORTS, TODAY

warnings.filterwarnings("ignore", category=DeprecationWarning)

TARGETS = ["PTS", "REB", "AST", "FG3M", "PRA"]
ROLL = ["PTS", "REB", "AST", "FG3M", "PRA", "MIN", "FGA", "FG3A", "FTA", "TOV", "OREB"]
POS_STATS = ["PTS", "REB", "AST", "FG3M"]
MISS_COLS = ["p_MIN_l10", "p_PTS_l10", "p_FGA_l10", "p_AST_l10", "p_REB_l10"]


# ============================================================================ scraping
def _call(endpoint, retries=5, **kw):
    for i in range(retries):
        try:
            res = endpoint(timeout=90, **kw)
            time.sleep(0.7)  # be polite to stats.nba.com
            return res
        except Exception as e:  # noqa: BLE001 - the API throws many kinds of errors
            wait = 3 * (i + 1)
            print(f"   retry {i + 1}/{retries} after error: {type(e).__name__}; sleeping {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"{endpoint.__name__} failed after {retries} tries: {kw}")


def fetch(force=False):
    from nba_api.stats.endpoints import leaguegamelog, leagueseasonmatchups, playerindex

    jobs = {
        "player": lambda s: _call(leaguegamelog.LeagueGameLog, season=s, player_or_team_abbreviation="P"),
        "team": lambda s: _call(leaguegamelog.LeagueGameLog, season=s, player_or_team_abbreviation="T"),
        "pos": lambda s: _call(playerindex.PlayerIndex, season=s),
        "matchups": lambda s: _call(leagueseasonmatchups.LeagueSeasonMatchups, season=s),
    }
    allpath = RAW / "nba_posall.parquet"  # every player ever, for positions of retired players
    if not allpath.exists() or force:
        print("  NBA all-time player index ...", flush=True)
        _call(playerindex.PlayerIndex, season=NBA_CURRENT, historical_nullable="1").get_data_frames()[0].to_parquet(allpath)
    for s in NBA_SEASONS:
        for kind, job in jobs.items():
            path = RAW / f"nba_{kind}_{s}.parquet"
            if path.exists() and s != NBA_CURRENT and not force:
                continue
            print(f"  NBA {s} {kind} ...", flush=True)
            df = job(s).get_data_frames()[0]
            df["SEASON"] = s
            df.to_parquet(path)
            print(f"     {len(df):,} rows")


def _load(kind):
    files = sorted(RAW.glob(f"nba_{kind}_*.parquet"))
    if not files:
        raise SystemExit("No NBA data yet - run:  python sportsbet.py fetch --sport nba")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def upcoming_games(days=1):
    """Games scheduled from today through today+days (from the NBA scoreboard)."""
    from nba_api.stats.endpoints import scoreboardv2
    from nba_api.stats.static import teams

    abbr = {t["id"]: t["abbreviation"] for t in teams.get_teams()}
    rows = []
    for k in range(days + 1):
        d = TODAY + timedelta(days=k)
        gh = _call(scoreboardv2.ScoreboardV2, game_date=d.isoformat()).get_data_frames()[0]
        for _, g in gh.iterrows():
            if g["GAME_STATUS_ID"] != 1:  # 1 = not started yet
                continue
            rows.append({"date": pd.Timestamp(d), "game_id": g["GAME_ID"], "home": abbr[g["HOME_TEAM_ID"]],
                         "away": abbr[g["VISITOR_TEAM_ID"]], "tipoff": g["GAME_STATUS_TEXT"]})
    df = pd.DataFrame(rows, columns=["date", "game_id", "home", "away", "tipoff"])
    return df.drop_duplicates("game_id").drop_duplicates(["date", "home"])


# ============================================================================ tables
def _prep_logs():
    p = _load("player")
    t = _load("team")
    pos = _load("pos")
    for df in (p, t):
        df["date"] = pd.to_datetime(df["GAME_DATE"])
        df["HOME"] = df["MATCHUP"].str.contains("vs.").astype(int)
        df["OPP"] = df["MATCHUP"].str.split(" ").str[-1]
        df["TEAM"] = df["TEAM_ABBREVIATION"]
        df["PLAYOFF"] = df["GAME_ID"].str.startswith("004").astype(int)
    p["PRA"] = p["PTS"] + p["REB"] + p["AST"]

    # Position: G / F / C (first listed). Fall back to the player's most recent listing.
    pos["POS"] = pos["POSITION"].fillna("").str[0].replace("", np.nan)
    pos = pos.dropna(subset=["POS"])
    by_season = pos[["PERSON_ID", "SEASON", "POS"]].drop_duplicates(["PERSON_ID", "SEASON"])
    latest = pos.sort_values("SEASON").drop_duplicates("PERSON_ID", keep="last")[["PERSON_ID", "POS"]]
    p = p.merge(by_season, left_on=["PLAYER_ID", "SEASON"], right_on=["PERSON_ID", "SEASON"], how="left")
    p["POS"] = p["POS"].fillna(p["PLAYER_ID"].map(latest.set_index("PERSON_ID")["POS"]))
    allp = RAW / "nba_posall.parquet"
    if allp.exists():
        a = pd.read_parquet(allp)
        a = a.assign(POS=a["POSITION"].fillna("").str[0]).query("POS != ''").drop_duplicates("PERSON_ID")
        p["POS"] = p["POS"].fillna(p["PLAYER_ID"].map(a.set_index("PERSON_ID")["POS"]))
    # Players with no listing (mostly retired): infer from box-score profile.
    car = p.groupby("PLAYER_ID")[["AST", "REB", "FG3A", "MIN"]].sum()
    mins = car["MIN"].clip(lower=1)
    guess = np.where((car["REB"] / mins > 0.27) & (car["FG3A"] / mins < 0.08), "C",
                     np.where(car["AST"] / mins > 0.13, "G", "F"))
    p["POS"] = p["POS"].fillna(p["PLAYER_ID"].map(pd.Series(guess, index=car.index)))
    p = p.drop(columns=["PERSON_ID"])

    # Team possessions / ratings
    t["POSS"] = t["FGA"] + 0.44 * t["FTA"] - t["OREB"] + t["TOV"]
    opp = t[["GAME_ID", "TEAM", "PTS", "POSS", "FG3M", "REB"]].rename(
        columns={"TEAM": "OPP", "PTS": "OPP_PTS", "POSS": "OPP_POSS", "FG3M": "OPP_FG3M", "REB": "OPP_REB"})
    t = t.merge(opp, on=["GAME_ID", "OPP"])
    t["PACE"] = (t["POSS"] + t["OPP_POSS"]) / 2
    t["ORTG"] = 100 * t["PTS"] / t["PACE"]
    t["DRTG"] = 100 * t["OPP_PTS"] / t["PACE"]
    t["MARGIN"] = t["PTS"] - t["OPP_PTS"]
    return p, t, pos


def _states(p, t):
    team_cols = ["PTS", "OPP_PTS", "ORTG", "DRTG", "PACE", "MARGIN", "OPP_FG3M", "OPP_REB"]
    team_state = C.rolling_state(t, "TEAM", "date", team_cols, (5, 15), "tm_")

    # What each defense allows to each position, per game.
    allowed = p.groupby(["GAME_ID", "date", "OPP", "POS"])[POS_STATS].sum().reset_index()
    pos_state = C.rolling_state(allowed, ["OPP", "POS"], "date", POS_STATS, (15,), "posdef_")
    pos_state = pos_state.drop(columns=["posdef_n_games", "posdef_last_date"])

    player_state = C.rolling_state(p, "PLAYER_ID", "date", ROLL, (5, 10, 30), "p_", ewm_span=10)
    # Volatility of the main targets
    ps = p.sort_values(["PLAYER_ID", "date"]).reset_index(drop=True)
    sd = ps.groupby("PLAYER_ID", sort=False)[TARGETS].rolling(10, min_periods=3).std().reset_index(drop=True)
    sd.columns = [f"p_{c}_sd10" for c in TARGETS]
    sd[["PLAYER_ID", "date"]] = ps[["PLAYER_ID", "date"]]
    player_state = player_state.merge(sd.drop_duplicates(["PLAYER_ID", "date"], keep="last"), on=["PLAYER_ID", "date"])

    vs_state = C.vs_opponent_state(p, "PLAYER_ID", "OPP", "date", TARGETS)
    return team_state, pos_state, player_state, vs_state


def _missing(p, player_state):
    """Per team-game: rolling minutes/points/etc. of regulars who sat out (injury proxy)."""
    d = p[["PLAYER_ID", "TEAM", "GAME_ID", "date"]].merge(
        player_state[["PLAYER_ID", "date", "p_n_games"] + MISS_COLS], on=["PLAYER_ID", "date"], how="left")
    d["is_reg"] = (d["p_MIN_l10"] >= 20) & (d["p_n_games"] >= 5)
    return C.missing_regulars(d, "TEAM", "GAME_ID", "date", "PLAYER_ID", MISS_COLS, "is_reg")


def _tidy_miss(miss):
    m = miss.rename(columns=lambda c: c.replace("miss_p_", "miss_").replace("_l10", ""))
    m["date"] = m["date"].astype("datetime64[ns]")
    return m


def _join_missing(f, miss, team_col="TEAM", opp_col="OPP", own_prefix="tm_", opp_prefix="opp_"):
    m = _tidy_miss(miss)
    mc = [c for c in m.columns if c.startswith("miss")]
    f = f.copy()
    f["date"] = f["date"].astype("datetime64[ns]")
    f = f.merge(m.rename(columns={"TEAM": team_col, **{c: own_prefix + c for c in mc}}), on=[team_col, "date"], how="left")
    f = f.merge(m.rename(columns={"TEAM": opp_col, **{c: opp_prefix + c for c in mc}}), on=[opp_col, "date"], how="left")
    for c in mc:
        f[[own_prefix + c, opp_prefix + c]] = f[[own_prefix + c, opp_prefix + c]].fillna(0)
    return f


def _defender_matchups(p):
    """For each (season S, scorer, opposing team): how the scorer did in PRIOR seasons
    against the defenders on that team's season-S roster, relative to his overall rate.
    This is the player-vs-player matchup signal."""
    m = _load("matchups")
    # Roster = the last team each player suited up for in that season (from game logs).
    roster = (p.sort_values("date").drop_duplicates(["PLAYER_ID", "SEASON"], keep="last")
              [["PLAYER_ID", "SEASON", "TEAM"]].rename(columns={"PLAYER_ID": "DEF_PLAYER_ID", "TEAM": "DEF_TEAM"}))
    out = []
    seasons = sorted(m["SEASON"].unique())
    for i, s in enumerate(seasons):
        prior = m[m["SEASON"] < s]
        if prior.empty:
            continue
        pair = prior.groupby(["OFF_PLAYER_ID", "DEF_PLAYER_ID"])[["PLAYER_PTS", "PARTIAL_POSS"]].sum().reset_index()
        overall = pair.groupby("OFF_PLAYER_ID")[["PLAYER_PTS", "PARTIAL_POSS"]].sum()
        overall_rate = (100 * overall["PLAYER_PTS"] / overall["PARTIAL_POSS"]).rename("rate_all")
        pair = pair.merge(roster[roster["SEASON"] == s], on="DEF_PLAYER_ID")
        agg = pair.groupby(["OFF_PLAYER_ID", "DEF_TEAM"])[["PLAYER_PTS", "PARTIAL_POSS"]].sum().reset_index()
        agg = agg[agg["PARTIAL_POSS"] >= 40]
        agg["def_matchup_rate"] = 100 * agg["PLAYER_PTS"] / agg["PARTIAL_POSS"]
        agg = agg.merge(overall_rate, left_on="OFF_PLAYER_ID", right_index=True)
        agg["def_matchup_diff"] = agg["def_matchup_rate"] - agg["rate_all"]
        agg["def_matchup_poss"] = agg["PARTIAL_POSS"]
        agg["SEASON"] = s
        out.append(agg[["SEASON", "OFF_PLAYER_ID", "DEF_TEAM", "def_matchup_diff", "def_matchup_poss"]])
    return pd.concat(out, ignore_index=True)


def build_features(rows, p, t, pos, states=None, miss=None):
    """rows: one row per (player, game) with PLAYER_ID, TEAM, OPP, POS, HOME, date, SEASON.
    miss: per (TEAM, date) production of teammates who are out (see _missing)."""
    team_state, pos_state, player_state, vs_state = states or _states(p, t)
    f = C.asof_join(rows, player_state, "PLAYER_ID", "date")
    f["rest_days"] = (f["date"] - f["p_last_date"]).dt.days.clip(upper=10)
    f = C.asof_join(f, vs_state, ["PLAYER_ID", "OPP"], "date")
    for s in TARGETS:  # how he does vs this opponent relative to his recent form
        f[f"vs_{s}_diff"] = f[f"vs_{s}"] - f[f"p_{s}_l30"]
    own = team_state.rename(columns=lambda c: c.replace("tm_", "own_") if c.startswith("tm_") else c)
    f = C.asof_join(f, own, "TEAM", "date")
    opp = team_state.rename(columns=lambda c: c.replace("tm_", "opp_") if c.startswith("tm_") else c)
    opp = opp.rename(columns={"TEAM": "OPP"})
    f = C.asof_join(f, opp, "OPP", "date")
    f["exp_pace"] = (f["own_PACE_l15"] + f["opp_PACE_l15"]) / 2
    f = C.asof_join(f, pos_state, ["OPP", "POS"], "date")

    dm = _defender_matchups(p)
    f = f.merge(dm, left_on=["SEASON", "PLAYER_ID", "OPP"], right_on=["SEASON", "OFF_PLAYER_ID", "DEF_TEAM"],
                how="left").drop(columns=["OFF_PLAYER_ID", "DEF_TEAM"])
    f["POS_CODE"] = f["POS"].map({"G": 0, "F": 1, "C": 2})
    if miss is not None:
        f = _join_missing(f, miss)
        # his share of the vacated production matters more for bigger usage players
        f["usage_x_miss"] = f["p_FGA_l10"] * f["tm_miss_FGA"] / 10
    return f


def feature_columns(f):
    drop = {"PLAYER_ID", "TEAM", "OPP", "POS", "date", "SEASON", "GAME_ID", "PLAYER_NAME",
            "p_last_date", "own_last_date", "opp_last_date", "own_n_games", "opp_n_games"}
    return [c for c in f.columns if c not in drop and not c.startswith("y_")
            and pd.api.types.is_numeric_dtype(f[c])]


def _training_frame():
    p, t, pos = _prep_logs()
    rows = p[["PLAYER_ID", "PLAYER_NAME", "TEAM", "OPP", "POS", "HOME", "PLAYOFF", "date", "SEASON", "GAME_ID"] + TARGETS + ["MIN"]]
    rows = rows.rename(columns={**{s: f"y_{s}" for s in TARGETS}, "MIN": "y_MIN"})
    states = _states(p, t)
    miss, _ = _missing(p, states[2])
    f = build_features(rows, p, t, pos, states, miss)
    # Only rotation players with some history - the population we'd actually bet on.
    f = f[(f["p_n_games"] >= 5) & (f["p_MIN_l10"] >= 15)].reset_index(drop=True)
    return f, (p, t, pos, states, miss)


# ============================================================================ team model
def _team_frame(t, rows=None, miss=None):
    team_cols = ["PTS", "OPP_PTS", "ORTG", "DRTG", "PACE", "MARGIN"]
    st = C.rolling_state(t, "TEAM", "date", team_cols, (5, 15), "tm_")
    base = rows if rows is not None else t[["TEAM", "OPP", "HOME", "date", "SEASON", "PTS", "GAME_ID"]]
    f = C.asof_join(base, st, "TEAM", "date")
    f["rest_days"] = (f["date"] - f["tm_last_date"]).dt.days.clip(upper=10)
    o = st.rename(columns=lambda c: c.replace("tm_", "o_") if c.startswith("tm_") else c).rename(columns={"TEAM": "OPP"})
    f = C.asof_join(f, o, "OPP", "date")
    f["o_rest_days"] = (f["date"] - f["o_last_date"]).dt.days.clip(upper=10)
    f["exp_pace"] = (f["tm_PACE_l15"] + f["o_PACE_l15"]) / 2
    f["off_vs_def"] = f["tm_ORTG_l15"] - f["o_DRTG_l15"]  # >0: good offense meets bad defense
    if miss is not None:
        f = _join_missing(f, miss, own_prefix="tm_", opp_prefix="o_")
    return f


TEAM_FEATS = ["HOME", "rest_days", "o_rest_days", "exp_pace", "off_vs_def"] + [
    f"{p}_{c}_l{w}" for p in ("tm", "o") for c in ("PTS", "OPP_PTS", "ORTG", "DRTG", "PACE", "MARGIN") for w in (5, 15)] + [
    f"{p}_miss_{c}" for p in ("tm", "o") for c in ("n", "MIN", "PTS", "AST", "REB")]


# ============================================================================ train / test
def train():
    print("Building NBA player features ...")
    f, (_, _, _, _, miss) = _training_frame()
    feats = feature_columns(f)
    hist, cur = f[f["SEASON"] < NBA_CURRENT], f[f["SEASON"] == NBA_CURRENT]
    print(f"  train rows (seasons {f['SEASON'].min()}..prev): {len(hist):,}   test rows ({NBA_CURRENT}): {len(cur):,}")
    report = [f"# NBA backtest - trained on history, tested on {NBA_CURRENT}\n"]
    bundle, bt_rows, mae_rows = {}, [], []
    for s in TARGETS:
        m = C.StatModel(f"y_{s}", feats).fit(hist)
        pred = m.predict(cur)
        m.set_residuals(cur, pred)
        y = cur[f"y_{s}"].values
        base = cur[f"p_{s}_l10"].values
        line = C.prop_line(base)
        p_over = m.prob_over(pred, line)
        mae, mae_b = np.mean(np.abs(y - pred)), np.mean(np.abs(y - base))
        report.append(f"## {s}\nMAE model {mae:.2f} vs last-10 average {mae_b:.2f} "
                      f"({100 * (1 - mae / mae_b):+.1f}%)\n")
        bt = C.pick_backtest(p_over, y, line)
        bt_rows.append(bt.assign(sport="NBA", stat=s, line_type="proxy (last-10 avg)"))
        mae_rows.append({"sport": "NBA", "stat": s, "mae_model": mae, "mae_baseline": mae_b, "n_test": len(cur)})
        report.append("Betting the proxy line (last-10 avg rounded to .5):\n\n" + C.fmt(bt) + "\n")
        report.append("Calibration:\n\n" + C.calibration(p_over, y, line).reset_index().pipe(C.fmt) + "\n")
        print(f"  {s:5s} MAE {mae:.2f} (baseline {mae_b:.2f})")
        # Refit on everything for live predictions, keep out-of-sample residuals.
        final = C.StatModel(f"y_{s}", feats).fit(f)
        final.resid = m.resid
        bundle[s] = final

    # ---- team points model
    _, t, _ = _prep_logs()
    tf = _team_frame(t, miss=miss)
    tf = tf[tf["tm_n_games"] >= 5]
    th, tc = tf[tf["SEASON"] < NBA_CURRENT], tf[tf["SEASON"] == NBA_CURRENT]
    tm = C.StatModel("PTS", TEAM_FEATS).fit(th)
    tp = tm.predict(tc)
    tm.set_residuals(tc, tp)
    mae, mae_b = np.mean(np.abs(tc["PTS"] - tp)), np.mean(np.abs(tc["PTS"] - tc["tm_PTS_l15"]))
    report.append(f"## Team points\nMAE model {mae:.2f} vs 15-game average {mae_b:.2f}\n")
    print(f"  TEAM  MAE {mae:.2f} (baseline {mae_b:.2f})")
    final = C.StatModel("PTS", TEAM_FEATS).fit(tf)
    final.resid = tm.resid
    bundle["TEAM_PTS"] = final

    mae_rows.append({"sport": "NBA", "stat": "TEAM_PTS", "mae_model": mae, "mae_baseline": mae_b, "n_test": len(tc)})
    pd.concat(bt_rows).to_csv(REPORTS / "nba_backtest.csv", index=False)
    pd.DataFrame(mae_rows).to_csv(REPORTS / "nba_accuracy.csv", index=False)
    C.save(bundle, "nba")
    (REPORTS / "nba_backtest.md").write_text("\n".join(report))
    print(f"  saved models + reports to {REPORTS.parent}")


# ============================================================================ predict
def predict(lines=None, top=25, days=1):
    bundle = C.load("nba")
    p, t, pos = _prep_logs()
    games = upcoming_games(days)
    if games.empty:
        print("No upcoming NBA games found.")
        return
    print(f"Upcoming NBA games: {len(games)}")
    games["game"] = games["away"] + " @ " + games["home"]

    # ---- who is actually available
    inj = INJ.load_or_fetch("nba")
    out_keys = set(inj.loc[inj["out"], "key"])
    cur = p[p["SEASON"] == NBA_CURRENT]
    # A player who sat his team's last 3 games is out even if no report says so.
    last3 = cur.sort_values("date").groupby("TEAM")["GAME_ID"].apply(lambda g: list(dict.fromkeys(g))[-3:])
    played = cur.groupby("PLAYER_ID")["GAME_ID"].apply(set)

    recent = p[p["date"] >= p["date"].max() - pd.Timedelta(days=14)]
    last_team = p.sort_values("date").drop_duplicates("PLAYER_ID", keep="last")[["PLAYER_ID", "TEAM", "PLAYER_NAME", "POS"]]
    rot = recent.groupby("PLAYER_ID")["MIN"].mean()
    last_team = last_team[last_team["PLAYER_ID"].map(rot).fillna(0) >= 18].copy()
    last_team["injury"] = INJ.tag(last_team["PLAYER_NAME"], inj)
    sat3 = last_team.apply(lambda r: not (set(last3.get(r["TEAM"], [])) & played.get(r["PLAYER_ID"], set())), axis=1)
    is_out = last_team["PLAYER_NAME"].map(INJ.norm).isin(out_keys) | sat3
    last_team.loc[sat3 & (last_team["injury"] == ""), "injury"] = "Out (missed last 3)"
    removed = last_team[is_out]
    print(f"  removed {len(removed)} rotation players who are out: "
          + ", ".join(removed["PLAYER_NAME"].head(12)) + (" ..." if len(removed) > 12 else ""))
    avail = last_team[~is_out]

    # ---- missing-teammate features for tonight, from the OUT list
    states = _states(p, t)
    miss_hist, roster_state = _missing(p, states[2])
    name_of = p.drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID")["PLAYER_NAME"]
    all_names = p.drop_duplicates("PLAYER_ID", keep="last")[["PLAYER_ID", "PLAYER_NAME"]]
    out_ids = set(all_names.loc[all_names["PLAYER_NAME"].map(INJ.norm).isin(out_keys), "PLAYER_ID"]) | set(removed["PLAYER_ID"])
    team_games = pd.concat([games.rename(columns={"home": "TEAM"})[["TEAM", "date"]],
                            games.rename(columns={"away": "TEAM"})[["TEAM", "date"]]])
    miss_live = C.missing_live(roster_state, team_games, "TEAM", "date", out_ids, MISS_COLS)
    miss_all = pd.concat([miss_hist, miss_live], ignore_index=True)
    # Names of the regulars each team is missing, for the "why" column / dashboard
    gap = np.timedelta64(21, "D")
    today = np.datetime64(TODAY, "D")
    out_names = {tm: [name_of.get(pid, "?") for pid, (ld, v, r) in roster.items()
                      if r and pid in out_ids and today - ld <= gap]
                 for tm, roster in roster_state.items()}

    rows = []
    for _, g in games.iterrows():
        for team, opp, home in ((g["home"], g["away"], 1), (g["away"], g["home"], 0)):
            for _, pl in avail[avail["TEAM"] == team].iterrows():
                rows.append({**pl.to_dict(), "OPP": opp, "HOME": home, "PLAYOFF": 0, "date": g["date"],
                             "SEASON": NBA_CURRENT, "game": g["game"], "tipoff": g["tipoff"]})
    rows = pd.DataFrame(rows).drop_duplicates(["PLAYER_ID", "OPP", "date"])
    f = build_features(rows, p, t, pos, states, miss_all)

    # Rank every defense by what it currently allows to each position (1 = most).
    ps = states[1].sort_values("date").drop_duplicates(["OPP", "POS"], keep="last")
    ranks = {}
    for s in POS_STATS:
        r = ps.assign(rk=ps.groupby("POS")[f"posdef_{s}_l15"].rank(ascending=False, method="min"))
        ranks[s] = r.set_index(["OPP", "POS"])["rk"]

    out = []
    for s in TARGETS:
        m = bundle[s]
        pred = m.predict(f)
        base = f[f"p_{s}_l10"].values
        d = f[["PLAYER_NAME", "TEAM", "OPP", "POS", "date", "game", "tipoff", "injury"]].copy()
        d["stat"], d["proj"], d["season_avg"], d["l10_avg"] = s, pred, f[f"p_{s}_l30"].values, base
        d["line"], d["line_src"] = C.prop_line(base), "proxy(l10)"
        d["vs_opp_diff"] = f[f"vs_{s}_diff"].values
        d["vs_opp_games"] = f["vs_n"].values
        d["opp_pos_allowed"] = f.get(f"posdef_{s}_l15", np.nan)
        d["def_matchup_diff"] = f["def_matchup_diff"].values
        d["team_missing_pts"] = f["tm_miss_PTS"].values
        d["teammates_out"] = d["TEAM"].map(lambda tm: ", ".join(out_names.get(tm, [])))
        if s in ranks:
            d["opp_pos_rank"] = pd.MultiIndex.from_frame(d[["OPP", "POS"]]).map(ranks[s].to_dict().get)
        out.append(d)
    props = pd.concat(out, ignore_index=True)
    props = _apply_lines(props, lines, "nba")
    props["p_over"] = np.nan
    for s in TARGETS:
        k = props["stat"] == s
        props.loc[k, "p_over"] = bundle[s].prob_over(props.loc[k, "proj"], props.loc[k, "line"])
    props["pick"] = np.where(props["p_over"] >= 0.5, "OVER", "UNDER")
    props["confidence"] = np.maximum(props["p_over"], 1 - props["p_over"])
    props["edge"] = props["proj"] - props["line"]
    props["why"] = props.apply(_why, axis=1)
    props = props.sort_values("confidence", ascending=False)

    team_rows = []
    for _, g in games.iterrows():
        team_rows += [{"TEAM": g["home"], "OPP": g["away"], "HOME": 1, "date": g["date"], "SEASON": NBA_CURRENT,
                       "game": g["game"], "tipoff": g["tipoff"]},
                      {"TEAM": g["away"], "OPP": g["home"], "HOME": 0, "date": g["date"], "SEASON": NBA_CURRENT,
                       "game": g["game"], "tipoff": g["tipoff"]}]
    tf = _team_frame(t, pd.DataFrame(team_rows), miss_all)
    tf["proj_pts"] = bundle["TEAM_PTS"].predict(tf)
    tf = tf.merge(tf[["TEAM", "OPP", "date", "proj_pts"]].rename(columns={"TEAM": "OPP", "OPP": "TEAM", "proj_pts": "opp_proj"}),
                  on=["TEAM", "OPP", "date"])
    tf["proj_total"] = tf["proj_pts"] + tf["opp_proj"]
    tf["proj_margin"] = tf["proj_pts"] - tf["opp_proj"]
    tf["players_out"] = tf["TEAM"].map(lambda tm: ", ".join(out_names.get(tm, [])))
    teams = tf[["game", "date", "tipoff", "TEAM", "OPP", "HOME", "proj_pts", "opp_proj", "proj_total", "proj_margin",
                "tm_ORTG_l15", "o_DRTG_l15", "tm_DRTG_l15", "tm_PACE_l15", "off_vs_def", "tm_PTS_l15",
                "tm_miss_PTS", "players_out"]].sort_values("off_vs_def", ascending=False)

    _report("NBA", props, teams, top, "team matchups (good offense vs bad defense first)")


def _apply_lines(props, lines, sport):
    if lines is None:
        return props
    L = pd.read_csv(lines)
    L = L[L["sport"].str.lower() == sport]
    if L.empty:
        return props
    L["key"] = L["player"].str.lower().str.strip() + "|" + L["stat"].str.upper()
    props["key"] = props["PLAYER_NAME"].str.lower().str.strip() + "|" + props["stat"].str.upper()
    lm = L.set_index("key")["line"]
    hit = props["key"].isin(lm.index)
    props.loc[hit, "line"] = props.loc[hit, "key"].map(lm)
    props.loc[hit, "line_src"] = "book"
    print(f"  matched {hit.sum()} of {len(L)} supplied {sport.upper()} lines")
    return props.drop(columns="key")


def _why(r):
    bits = []
    inj = r.get("injury")
    if isinstance(inj, str) and inj:
        bits.append(f"⚠️ {inj}")
    if pd.notna(r.get("team_missing_pts")) and r["team_missing_pts"] >= 12:
        bits.append(f"teammates out ({r['teammates_out']}): {r['team_missing_pts']:.0f} pts/g missing")
    if pd.notna(r.get("vs_opp_diff")) and r.get("vs_opp_games", 0) >= 2 and abs(r["vs_opp_diff"]) >= 3:
        bits.append(f"{r['vs_opp_diff']:+.1f} vs {r['OPP']} in {int(r['vs_opp_games'])} gms")
    if r["stat"] in ("PTS", "PRA") and pd.notna(r.get("def_matchup_diff")) and abs(r["def_matchup_diff"]) >= 5:
        bits.append(f"{r['def_matchup_diff']:+.0f} pts/100 vs {r['OPP']} defenders")
    if pd.notna(r.get("opp_pos_rank")):
        bits.append(f"{r['OPP']} defense ranks #{int(r['opp_pos_rank'])} in {r['stat']} allowed to {r['POS']}s (1=worst)")
    if abs(r["proj"] - r["season_avg"]) >= 0.15 * max(r["season_avg"], 1):
        bits.append(f"proj {r['proj']:.1f} vs avg {r['season_avg']:.1f}")
    return "; ".join(bits)


def _report(sport, props, teams, top, team_title):
    stamp = TODAY.isoformat()
    props.to_csv(REPORTS / f"{sport.lower()}_props_{stamp}.csv", index=False)
    teams.to_csv(REPORTS / f"{sport.lower()}_teams_{stamp}.csv", index=False)
    show = props.head(top)[["PLAYER_NAME", "TEAM", "OPP", "stat", "line", "line_src", "proj", "pick", "confidence", "why"]]
    print(f"\n=== {sport} top {top} player-prop outliers ===")
    print(C.fmt(show))
    print(f"\n=== {sport} {team_title} ===")
    print(C.fmt(teams.head(top)))
    print(f"\nFull results in {REPORTS}")


# ============================================================================ matchup tool
def matchup(player, vs):
    """Show a scorer's history vs each defender on a team, plus game logs vs that team."""
    p, _, pos = _prep_logs()
    m = _load("matchups")
    cand = p[p["PLAYER_NAME"].str.contains(player, case=False)]
    if cand.empty:
        raise SystemExit(f"No player matching '{player}'")
    pid, name = cand.iloc[-1][["PLAYER_ID", "PLAYER_NAME"]]
    cur = p[p["SEASON"] == NBA_CURRENT].sort_values("date").drop_duplicates("PLAYER_ID", keep="last")
    roster = cur[cur["TEAM"] == vs.upper()]["PLAYER_ID"]
    mm = m[(m["OFF_PLAYER_ID"] == pid) & (m["DEF_PLAYER_ID"].isin(roster))]
    agg = mm.groupby("DEF_PLAYER_NAME")[["GP", "PARTIAL_POSS", "PLAYER_PTS", "MATCHUP_FGM", "MATCHUP_FGA"]].sum()
    allm = m[m["OFF_PLAYER_ID"] == pid][["PLAYER_PTS", "PARTIAL_POSS"]].sum()
    agg["pts_per_100"] = 100 * agg["PLAYER_PTS"] / agg["PARTIAL_POSS"]
    agg["vs_his_norm"] = agg["pts_per_100"] - 100 * allm["PLAYER_PTS"] / allm["PARTIAL_POSS"]
    print(f"\n{name} vs current {vs.upper()} defenders (2017-18 onward, tracked possessions):")
    print(C.fmt(agg.sort_values("PARTIAL_POSS", ascending=False).reset_index()))
    g = p[(p["PLAYER_ID"] == pid) & (p["OPP"] == vs.upper())].sort_values("date")
    print(f"\nGame log vs {vs.upper()} (last 10):")
    print(C.fmt(g.tail(10)[["GAME_DATE", "MATCHUP", "MIN", "PTS", "REB", "AST", "FG3M"]], ".0f"))
    print(f"Career avg vs {vs.upper()}: {g['PTS'].mean():.1f} pts vs overall {p[p['PLAYER_ID'] == pid]['PTS'].mean():.1f}")
