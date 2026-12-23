"""NFL: nflverse data, player-prop + spread/total models, backtests against real Vegas lines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as C
from . import injuries as INJ
from .config import NFL_CURRENT, NFL_SEASONS, RAW, REPORTS, TODAY

# stat -> positions it applies to
TARGETS = {
    "passing_yards": ["QB"], "passing_tds": ["QB"], "completions": ["QB"], "attempts": ["QB"],
    "rushing_yards": ["QB", "RB"], "carries": ["RB"],
    "receptions": ["RB", "WR", "TE"], "receiving_yards": ["RB", "WR", "TE"],
}
STATS = list(TARGETS) + ["targets", "receiving_air_yards", "passing_epa", "rushing_epa", "receiving_epa",
                         "receiving_tds", "rushing_tds", "fantasy_points_ppr"]
POS = ["QB", "RB", "WR", "TE"]
MISS_COLS = ["p_target_share_l8", "p_carry_share_l8", "p_passing_yards_l8", "p_receiving_yards_l8", "p_rushing_yards_l8"]
DEF_STATS = ["passing_yards", "passing_tds", "rushing_yards", "receptions", "receiving_yards", "fantasy_points_ppr"]


# ============================================================================ data
def fetch(force=False):
    import nflreadpy as nfl

    jobs = {
        "player": lambda s: nfl.load_player_stats([s]),
        "sched": lambda s: nfl.load_schedules([s]),
        "inj": lambda s: nfl.load_injuries([s]),
    }
    for s in NFL_SEASONS:
        for kind, job in jobs.items():
            path = RAW / f"nfl_{kind}_{s}.parquet"
            if path.exists() and s != NFL_CURRENT and not force:
                continue
            print(f"  NFL {s} {kind} ...", flush=True)
            try:
                df = job(s).to_pandas()
            except Exception as e:  # noqa: BLE001 - injuries missing for some years
                print(f"     skipped ({type(e).__name__})")
                continue
            df.to_parquet(path)
            print(f"     {len(df):,} rows")


def _load(kind):
    files = sorted(RAW.glob(f"nfl_{kind}_*.parquet"))
    if not files:
        raise SystemExit("No NFL data yet - run:  python sportsbet.py fetch --sport nfl")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _prep():
    sch = _load("sched")
    sch["date"] = pd.to_datetime(sch["gameday"])
    # nflverse: spread_line > 0 means the HOME team is favoured by that many points.
    sch["home_implied"] = (sch["total_line"] + sch["spread_line"]) / 2
    sch["away_implied"] = (sch["total_line"] - sch["spread_line"]) / 2
    sch["dome"] = sch["roof"].isin(["dome", "closed"]).astype(int)

    ps = _load("player")
    ps = ps[ps["position"].isin(POS)].copy()
    ps = ps.merge(sch[["game_id", "date", "home_team", "home_implied", "away_implied", "spread_line",
                       "total_line", "dome", "wind", "temp", "div_game"]], on="game_id", how="inner")
    ps["home"] = (ps["team"] == ps["home_team"]).astype(int)
    ps["implied"] = np.where(ps["home"] == 1, ps["home_implied"], ps["away_implied"])
    ps["spread_for"] = np.where(ps["home"] == 1, ps["spread_line"], -ps["spread_line"])
    ps["playoff"] = (ps["season_type"] != "REG").astype(int)
    for c in STATS:
        ps[c] = ps[c].fillna(0)
    # Opportunity shares within the team
    tm = ps.groupby(["game_id", "team"])[["targets", "carries", "receiving_air_yards"]].transform("sum")
    ps["target_share"] = ps["targets"] / tm["targets"].replace(0, np.nan)
    ps["carry_share"] = ps["carries"] / tm["carries"].replace(0, np.nan)
    ps["air_share"] = ps["receiving_air_yards"] / tm["receiving_air_yards"].replace(0, np.nan)
    return ps, sch


def _team_games(sch):
    g = sch.dropna(subset=["home_score"])
    home = pd.DataFrame({"team": g["home_team"], "opp": g["away_team"], "date": g["date"], "season": g["season"],
                         "pf": g["home_score"], "pa": g["away_score"]})
    away = pd.DataFrame({"team": g["away_team"], "opp": g["home_team"], "date": g["date"], "season": g["season"],
                         "pf": g["away_score"], "pa": g["home_score"]})
    return pd.concat([home, away], ignore_index=True)


def _states(ps, sch):
    roll = STATS + ["target_share", "carry_share", "air_share"]
    player = C.rolling_state(ps, "player_id", "date", roll, (3, 8), "p_", ewm_span=6)
    vs = C.vs_opponent_state(ps, "player_id", "opponent_team", "date", list(TARGETS))
    allowed = ps.groupby(["game_id", "date", "opponent_team", "position"])[DEF_STATS].sum().reset_index()
    posdef = C.rolling_state(allowed, ["opponent_team", "position"], "date", DEF_STATS, (6,), "posdef_")
    posdef = posdef.drop(columns=["posdef_n_games", "posdef_last_date"])
    tg = _team_games(sch)
    team = C.rolling_state(tg, "team", "date", ["pf", "pa"], (4, 10), "tm_")
    return player, vs, posdef, team


def _missing(ps, player_state):
    """Per team-game: target share / carries / passing of regulars who sat out."""
    d = ps[["player_id", "team", "game_id", "date", "position"]].merge(
        player_state[["player_id", "date", "p_n_games", "p_attempts_l8"] + MISS_COLS], on=["player_id", "date"], how="left")
    d["is_reg"] = (d["p_n_games"] >= 2) & ((d["p_target_share_l8"] >= 0.12) | (d["p_carry_share_l8"] >= 0.25)
                                           | ((d["position"] == "QB") & (d["p_attempts_l8"] >= 15)))
    return C.missing_regulars(d, "team", "game_id", "date", "player_id", MISS_COLS, "is_reg")


def _tidy_miss(miss):
    m = miss.rename(columns=lambda c: c.replace("miss_p_", "miss_").replace("_l8", ""))
    m["date"] = m["date"].astype("datetime64[ns]")
    return m


def _join_missing(f, miss, team_col, opp_col, own_prefix, opp_prefix):
    m = _tidy_miss(miss)
    mc = [c for c in m.columns if c.startswith("miss")]
    f = f.copy()
    f["date"] = f["date"].astype("datetime64[ns]")
    f = f.merge(m.rename(columns={"team": team_col, **{c: own_prefix + c for c in mc}}), on=[team_col, "date"], how="left")
    f = f.merge(m.rename(columns={"team": opp_col, **{c: opp_prefix + c for c in mc}}), on=[opp_col, "date"], how="left")
    for c in mc:
        f[[own_prefix + c, opp_prefix + c]] = f[[own_prefix + c, opp_prefix + c]].fillna(0)
    return f


def build_features(rows, states, miss=None):
    """rows: player_id, team, opponent_team, position, date, season, home, implied, spread_for, total_line, ..."""
    player, vs, posdef, team = states
    f = C.asof_join(rows, player, "player_id", "date")
    f["rest_days"] = (f["date"] - f["p_last_date"]).dt.days.clip(upper=21)
    f = C.asof_join(f, vs, ["player_id", "opponent_team"], "date")
    for s in TARGETS:
        f[f"vs_{s}_diff"] = f[f"vs_{s}"] - f[f"p_{s}_l8"]
    f = C.asof_join(f, posdef, ["opponent_team", "position"], "date")
    own = team.rename(columns=lambda c: c.replace("tm_", "own_") if c.startswith("tm_") else c)
    f = C.asof_join(f, own, "team", "date")
    opp = team.rename(columns=lambda c: c.replace("tm_", "opp_") if c.startswith("tm_") else c).rename(columns={"team": "opponent_team"})
    f = C.asof_join(f, opp, "opponent_team", "date")
    f["pos_code"] = f["position"].map({p: i for i, p in enumerate(POS)})
    if miss is not None:
        f = _join_missing(f, miss, "team", "opponent_team", "tm_", "opp_")
        f["share_x_miss"] = f["p_target_share_l8"].fillna(0) * f["tm_miss_target_share"]
    return f


ROW_COLS = ["player_id", "player_display_name", "team", "opponent_team", "position", "date", "season", "week",
            "home", "implied", "spread_for", "total_line", "dome", "wind", "temp", "div_game", "playoff"]


def feature_columns(f):
    drop = {"player_id", "season", "week", "p_last_date", "own_last_date", "opp_last_date"}
    return [c for c in f.columns if c not in drop and not c.startswith("y_") and pd.api.types.is_numeric_dtype(f[c])]


# ============================================================================ game model (spread / total)
def _game_frame(sch, games=None, miss=None):
    tg = _team_games(sch)
    st = C.rolling_state(tg, "team", "date", ["pf", "pa"], (4, 10), "t_")
    g = games if games is not None else sch.dropna(subset=["home_score", "spread_line", "total_line"])
    g = g[["game_id", "season", "week", "date", "home_team", "away_team", "spread_line", "total_line", "dome",
           "div_game", "home_rest", "away_rest", "home_score", "away_score"]].copy()
    h = st.rename(columns=lambda c: c.replace("t_", "h_") if c.startswith("t_") else c).rename(columns={"team": "home_team"})
    a = st.rename(columns=lambda c: c.replace("t_", "a_") if c.startswith("t_") else c).rename(columns={"team": "away_team"})
    g = C.asof_join(g, h, "home_team", "date")
    g = C.asof_join(g, a, "away_team", "date")
    g["margin"] = g["home_score"] - g["away_score"]
    g["total"] = g["home_score"] + g["away_score"]
    g["h_off_vs_a_def"] = g["h_pf_l10"] - g["a_pa_l10"]
    g["a_off_vs_h_def"] = g["a_pf_l10"] - g["h_pa_l10"]
    if miss is not None:
        g = _join_missing(g, miss, "home_team", "away_team", "h_", "a_")
    return g


GAME_FEATS = ["spread_line", "total_line", "dome", "div_game", "home_rest", "away_rest",
              "h_off_vs_a_def", "a_off_vs_h_def"] + [f"{s}_{c}_l{w}" for s in "ha" for c in ("pf", "pa") for w in (4, 10)] + [
    f"{s}_miss_{c}" for s in "ha" for c in ("n", "target_share", "carry_share", "passing_yards")]


# ============================================================================ train / test
def train():
    print("Building NFL player features ...")
    ps, sch = _prep()
    states = _states(ps, sch)
    miss, _ = _missing(ps, states[0])
    rows = ps[ROW_COLS + list(TARGETS)].rename(columns={s: f"y_{s}" for s in TARGETS})
    f = build_features(rows, states, miss)
    f = f[f["p_n_games"] >= 3].reset_index(drop=True)
    feats = feature_columns(f)
    report = [f"# NFL backtest - trained on {NFL_SEASONS[0]}..{NFL_CURRENT - 1}, tested on {NFL_CURRENT}\n"]
    bundle, bt_rows, mae_rows = {}, [], []
    for s, positions in TARGETS.items():
        d = f[f["position"].isin(positions)]
        # Only players with a real role in this stat (avoids backups dragging the model to 0)
        base_col = f"p_{s}_l8"
        d = d[d[base_col] >= d.groupby("position")[base_col].transform(lambda x: x.quantile(0.35))]
        hist, cur = d[d["season"] < NFL_CURRENT], d[d["season"] == NFL_CURRENT]
        m = C.StatModel(f"y_{s}", feats).fit(hist)
        pred = m.predict(cur)
        m.set_residuals(cur, pred)
        y, base = cur[f"y_{s}"].values, cur[base_col].values
        line = C.prop_line(base)
        p_over = m.prob_over(pred, line)
        mae, mae_b = np.mean(np.abs(y - pred)), np.mean(np.abs(y - base))
        print(f"  {s:16s} MAE {mae:6.2f} (baseline {mae_b:6.2f})  n_test={len(cur)}")
        report.append(f"## {s}\nMAE model {mae:.2f} vs last-8 average {mae_b:.2f} ({100 * (1 - mae / mae_b):+.1f}%)\n")
        bt = C.pick_backtest(p_over, y, line)
        bt_rows.append(bt.assign(sport="NFL", stat=s, line_type="proxy (last-8 avg)"))
        mae_rows.append({"sport": "NFL", "stat": s, "mae_model": mae, "mae_baseline": mae_b, "n_test": len(cur)})
        report.append("Betting the proxy line (last-8 avg rounded to .5):\n\n" + C.fmt(bt) + "\n")
        final = C.StatModel(f"y_{s}", feats).fit(d)
        final.resid = m.resid
        final.min_base = d[base_col].min()
        bundle[s] = final

    # ---- game model: margin and total, tested against the REAL closing lines
    g = _game_frame(sch, miss=miss)
    g = g[g["h_n_games"].fillna(0) >= 3]
    gh, gc = g[g["season"] < NFL_CURRENT], g[g["season"] == NFL_CURRENT]
    report.append("## Spreads & totals vs real closing lines\n")
    for tgt, line_col in (("margin", "spread_line"), ("total", "total_line")):
        m = C.StatModel(tgt, GAME_FEATS, loss="squared_error").fit(gh)
        pred = m.predict(gc)
        m.set_residuals(gc, pred)
        # P(margin > spread) == home covers; P(total > line) == over
        p = m.prob_over(pred, gc[line_col].values)
        bt = C.pick_backtest(p, gc[tgt].values, gc[line_col].values, thresholds=(0.52, 0.55, 0.58))
        report.append(f"### {tgt} (side = {'home cover' if tgt == 'margin' else 'over'})\n" + C.fmt(bt) + "\n")
        bt_rows.append(bt.assign(sport="NFL", stat="spread" if tgt == "margin" else "total", line_type="REAL Vegas closing line"))
        mae_rows.append({"sport": "NFL", "stat": "spread" if tgt == "margin" else "total",
                         "mae_model": np.mean(np.abs(gc[tgt] - pred)), "mae_baseline": np.mean(np.abs(gc[tgt] - gc[line_col])), "n_test": len(gc)})
        print(f"  game {tgt}: MAE {np.mean(np.abs(gc[tgt] - pred)):.2f} vs line {np.mean(np.abs(gc[tgt] - gc[line_col])):.2f}")
        final = C.StatModel(tgt, GAME_FEATS, loss="squared_error").fit(g)
        final.resid = m.resid
        bundle[f"GAME_{tgt}"] = final

    pd.concat(bt_rows).to_csv(REPORTS / "nfl_backtest.csv", index=False)
    pd.DataFrame(mae_rows).to_csv(REPORTS / "nfl_accuracy.csv", index=False)
    C.save(bundle, "nfl")
    (REPORTS / "nfl_backtest.md").write_text("\n".join(report))
    print(f"  saved models + reports to {REPORTS.parent}")


# ============================================================================ predict
def predict(lines=None, top=25):
    bundle = C.load("nfl")
    ps, sch = _prep()
    up = sch[sch["home_score"].isna() & (sch["season"] == NFL_CURRENT)]
    if up.empty:
        print("No upcoming NFL games.")
        return
    wk = up["week"].min()
    up = up[up["week"] == wk]
    print(f"Upcoming NFL games: week {wk}, {len(up)} games")

    up = up.copy()
    up["game"] = up["away_team"] + " @ " + up["home_team"]
    up["tipoff"] = up["weekday"].str[:3] + " " + up["gameday"].str[5:] + " " + up["gametime"].fillna("")

    # ---- availability: ESPN live report + nflverse weekly report + "sat the last 2 games"
    cur = ps[ps["season"] == NFL_CURRENT].sort_values("date")
    last = cur.drop_duplicates("player_id", keep="last").copy()
    last = last[last["week"] >= cur["week"].max() - 2]
    inj = INJ.load_or_fetch("nfl")
    out_keys = set(inj.loc[inj["out"], "key"])
    out_ids = set()
    try:
        w = _load("inj")
        w = w[w["season"] == NFL_CURRENT]
        w = w[w["week"] == w["week"].max()]
        out_ids = set(w[w["report_status"].isin(["Out", "Doubtful"])]["gsis_id"])
    except SystemExit:
        pass
    last2 = cur.groupby("team")["game_id"].apply(lambda g: list(dict.fromkeys(g))[-2:])
    played = cur.groupby("player_id")["game_id"].apply(set)
    sat2 = last.apply(lambda r: not (set(last2.get(r["team"], [])) & played.get(r["player_id"], set())), axis=1)
    last["injury"] = INJ.tag(last["player_display_name"], inj)
    last.loc[sat2 & (last["injury"] == ""), "injury"] = "Out (missed last 2)"
    is_out = last["player_display_name"].map(INJ.norm).isin(out_keys) | last["player_id"].isin(out_ids) | sat2
    removed = last[is_out]
    print(f"  removed {len(removed)} players who are out: " + ", ".join(removed["player_display_name"].head(12))
          + (" ..." if len(removed) > 12 else ""))
    out_ids |= set(removed["player_id"])
    last = last[~is_out]

    states = _states(ps, sch)
    miss_hist, roster_state = _missing(ps, states[0])
    team_games = pd.concat([up.rename(columns={"home_team": "team"})[["team", "date"]],
                            up.rename(columns={"away_team": "team"})[["team", "date"]]])
    miss_all = pd.concat([miss_hist, C.missing_live(roster_state, team_games, "team", "date", out_ids, MISS_COLS)],
                         ignore_index=True)
    name_of = ps.drop_duplicates("player_id", keep="last").set_index("player_id")["player_display_name"]
    today = np.datetime64(TODAY, "D")
    out_names = {tm: [name_of.get(pid, "?") for pid, (ld, v, r) in roster.items()
                      if r and pid in out_ids and today - ld <= np.timedelta64(21, "D")]
                 for tm, roster in roster_state.items()}

    rows = []
    for _, g in up.iterrows():
        for team, opp, home in ((g["home_team"], g["away_team"], 1), (g["away_team"], g["home_team"], 0)):
            for _, pl in last[last["team"] == team].iterrows():
                rows.append({"player_id": pl["player_id"], "player_display_name": pl["player_display_name"],
                             "game": g["game"], "tipoff": g["tipoff"], "injury": pl["injury"],
                             "team": team, "opponent_team": opp, "position": pl["position"], "date": g["date"],
                             "season": NFL_CURRENT, "week": wk, "home": home,
                             "implied": g["home_implied"] if home else g["away_implied"],
                             "spread_for": g["spread_line"] if home else -g["spread_line"],
                             "total_line": g["total_line"], "dome": g["dome"], "wind": g["wind"], "temp": g["temp"],
                             "div_game": g["div_game"], "playoff": 0})
    f = build_features(pd.DataFrame(rows), states, miss_all)

    # Defensive rank vs each position: 1 = allows the most.
    posdef = states[2].sort_values("date").drop_duplicates(["opponent_team", "position"], keep="last")
    out = []
    for s, positions in TARGETS.items():
        m = bundle[s]
        d = f[f["position"].isin(positions) & (f[f"p_{s}_l8"] >= m.min_base)].copy()
        if d.empty:
            continue
        r = pd.DataFrame({"PLAYER_NAME": d["player_display_name"], "TEAM": d["team"], "OPP": d["opponent_team"],
                          "POS": d["position"], "stat": s, "proj": m.predict(d), "season_avg": d[f"p_{s}_l8"],
                          "line": C.prop_line(d[f"p_{s}_l8"]), "line_src": "proxy(l8)",
                          "vs_opp_diff": d[f"vs_{s}_diff"], "vs_opp_games": d["vs_n"], "implied": d["implied"],
                          "date": d["date"], "game": d["game"], "tipoff": d["tipoff"], "injury": d["injury"],
                          "team_missing_share": d["tm_miss_target_share"]})
        r["teammates_out"] = r["TEAM"].map(lambda tm: ", ".join(out_names.get(tm, [])))
        dcol = {"passing_yards": "passing_yards", "passing_tds": "passing_tds", "completions": "passing_yards",
                "attempts": "passing_yards", "rushing_yards": "rushing_yards", "carries": "rushing_yards",
                "receptions": "receptions", "receiving_yards": "receiving_yards"}[s]
        rk = posdef.assign(rk=posdef.groupby("position")[f"posdef_{dcol}_l6"].rank(ascending=False, method="min"))
        rk = rk.set_index(["opponent_team", "position"])["rk"].to_dict()
        r["opp_pos_rank"] = [rk.get((o, p)) for o, p in zip(r["OPP"], r["POS"])]
        out.append(r)
    props = pd.concat(out, ignore_index=True)
    from .nba import _apply_lines, _report, _why
    props = _apply_lines(props, lines, "nfl")
    props["p_over"] = np.nan
    for s in TARGETS:
        k = props["stat"] == s
        if k.any():
            props.loc[k, "p_over"] = bundle[s].prob_over(props.loc[k, "proj"], props.loc[k, "line"])
    props["pick"] = np.where(props["p_over"] >= 0.5, "OVER", "UNDER")
    props["confidence"] = np.maximum(props["p_over"], 1 - props["p_over"])
    props["edge"] = props["proj"] - props["line"]
    props["why"] = props.apply(_why, axis=1)
    props["why"] = props["why"] + props["implied"].map(lambda x: f"; team implied {x:.1f} pts" if pd.notna(x) else "")
    big = props["team_missing_share"] >= 0.15
    props.loc[big, "why"] = props.loc[big].apply(
        lambda r: f"teammates out ({r['teammates_out']}): {r['team_missing_share']:.0%} of targets vacated; " + r["why"], axis=1)
    props = props.sort_values("confidence", ascending=False)

    # ---- spreads / totals vs the real posted lines
    g = _game_frame(sch, up.dropna(subset=["spread_line"]), miss_all)
    if not g.empty:
        g["proj_margin"] = bundle["GAME_margin"].predict(g)
        g["proj_total"] = bundle["GAME_total"].predict(g)
        g["p_home_cover"] = bundle["GAME_margin"].prob_over(g["proj_margin"], g["spread_line"])
        g["p_over"] = bundle["GAME_total"].prob_over(g["proj_total"], g["total_line"])
        g["spread_pick"] = np.where(g["p_home_cover"] >= 0.5, g["home_team"] + " " + (-g["spread_line"]).map("{:+.1f}".format),
                                    g["away_team"] + " " + g["spread_line"].map("{:+.1f}".format))
        g["spread_conf"] = np.maximum(g["p_home_cover"], 1 - g["p_home_cover"])
        g["total_pick"] = np.where(g["p_over"] >= 0.5, "OVER ", "UNDER ") + g["total_line"].astype(str)
        g["total_conf"] = np.maximum(g["p_over"], 1 - g["p_over"])
        g = g.merge(up[["game_id", "game", "tipoff"]], on="game_id", how="left")
        g["home_out"] = g["home_team"].map(lambda tm: ", ".join(out_names.get(tm, [])))
        g["away_out"] = g["away_team"].map(lambda tm: ", ".join(out_names.get(tm, [])))
        teams = g[["game", "date", "tipoff", "away_team", "home_team", "home_out", "away_out", "spread_line", "proj_margin", "spread_pick", "spread_conf",
                   "total_line", "proj_total", "total_pick", "total_conf", "h_off_vs_a_def", "a_off_vs_h_def"]]
        teams = teams.sort_values("spread_conf", ascending=False)
    else:
        teams = pd.DataFrame()
    _report("NFL", props, teams, top, "spreads & totals vs posted Vegas lines (backtest: roughly break-even, see reports/nfl_backtest.md)")
