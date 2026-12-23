"""Feature helpers and the modelling core shared by the NBA and NFL pipelines.

Leakage rule: every feature row for a game is built ONLY from games that finished
before that game's date. We do this by building "state" tables (rolling stats as of
right after each game) and joining them with merge_asof(allow_exact_matches=False).
The same join produces features for upcoming games that haven't been played yet.
"""
from __future__ import annotations

import math

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import MODELS, STD_ODDS


# --------------------------------------------------------------------------- features
def rolling_state(df, key, date_col, cols, windows, prefix, ewm_span=None):
    """Post-game rolling means of `cols` per `key`, one row per (key, date)."""
    key = [key] if isinstance(key, str) else list(key)
    d = df.sort_values(key + [date_col]).reset_index(drop=True)
    out = d[key + [date_col]].copy()
    g = d.groupby(key, sort=False)[cols]
    for w in windows:
        r = g.rolling(w, min_periods=1).mean().reset_index(drop=True)
        out[[f"{prefix}{c}_l{w}" for c in cols]] = r.values
    if ewm_span:
        e = g.transform(lambda s: s.ewm(span=ewm_span, min_periods=1).mean())
        out[[f"{prefix}{c}_ewm" for c in cols]] = e.values
    out[f"{prefix}n_games"] = d.groupby(key, sort=False).cumcount() + 1
    out[f"{prefix}last_date"] = d[date_col].values
    # Keep the final row if a key has two rows on the same date.
    return out.drop_duplicates(key + [date_col], keep="last")


def asof_join(left, state, key, date_col):
    """Attach the latest state strictly before each left row's date."""
    key = [key] if isinstance(key, str) else list(key)
    left = left.copy()
    left["_ord"] = np.arange(len(left))
    left[date_col] = left[date_col].astype("datetime64[ns]")
    l = left.sort_values(date_col)
    s = state.assign(**{date_col: state[date_col].astype("datetime64[ns]")}).sort_values(date_col)
    for k in key:  # merge_asof needs identical dtypes on the by-keys
        s[k] = s[k].astype(l[k].dtype)
    m = pd.merge_asof(l, s, on=date_col, by=key, allow_exact_matches=False)
    return m.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)


def vs_opponent_state(df, player_col, opp_col, date_col, stats, prefix="vs_"):
    """Player's running average against one specific opponent."""
    d = df.sort_values([player_col, opp_col, date_col]).reset_index(drop=True)
    out = d[[player_col, opp_col, date_col]].copy()
    g = d.groupby([player_col, opp_col], sort=False)[stats]
    out[[f"{prefix}{s}" for s in stats]] = g.expanding().mean().reset_index(drop=True).values
    out[f"{prefix}n"] = d.groupby([player_col, opp_col], sort=False).cumcount() + 1
    return out.drop_duplicates([player_col, opp_col, date_col], keep="last")


def missing_regulars(df, team, game, date, player, value_cols, reg_col, max_gap_days=21):
    """How much production each team was MISSING in each game.

    A "regular" is a player whose post-game rolling numbers qualify (`reg_col`) and who
    last played for this team within `max_gap_days`. For every team-game we sum
    `value_cols` (e.g. his rolling minutes / points) over regulars who did NOT play.
    This is how the model learns "star sits -> teammates get more usage".

    Returns (table with team/date/miss_* columns, final roster state for live games).
    """
    d = df.sort_values([date, game, team]).reset_index(drop=True)
    vals = d[value_cols].to_numpy(float)
    vals = np.nan_to_num(vals)
    reg = d[reg_col].to_numpy(bool)
    teams, games, players = d[team].to_numpy(), d[game].to_numpy(), d[player].to_numpy()
    dates = d[date].to_numpy("datetime64[D]")
    gap = np.timedelta64(max_gap_days, "D")

    state: dict = {}   # team -> {player: (last_date, values, is_regular)}
    where: dict = {}   # player -> current team
    out_rows = []
    bounds = np.flatnonzero((games[1:] != games[:-1]) | (teams[1:] != teams[:-1])) + 1
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(d)]):
        t, dt = teams[lo], dates[lo]
        present = set(players[lo:hi])
        roster = state.get(t, {})
        miss = np.zeros(len(value_cols))
        n = 0
        for p, (ld, v, r) in roster.items():
            if r and p not in present and dt - ld <= gap:
                miss += v
                n += 1
        out_rows.append((t, dt, n, *miss))
        for i in range(lo, hi):
            p = players[i]
            old = where.get(p)
            if old is not None and old != t:
                state[old].pop(p, None)  # traded: no longer "missing" from his old team
            state.setdefault(t, {})[p] = (dt, vals[i], reg[i])
            where[p] = t
    cols = [team, date, "miss_n"] + [f"miss_{c}" for c in value_cols]
    res = pd.DataFrame(out_rows, columns=cols)
    res[date] = pd.to_datetime(res[date])
    return res.drop_duplicates([team, date], keep="last"), state


def missing_live(state, games, team, date, out_ids, value_cols, max_gap_days=21):
    """Same miss_* numbers for upcoming games, using the injury report's OUT list."""
    rows = []
    for _, g in games.iterrows():
        t, dt = g[team], np.datetime64(pd.Timestamp(g[date]).date(), "D")
        miss, n = np.zeros(len(value_cols)), 0
        for p, (ld, v, r) in state.get(t, {}).items():
            if r and p in out_ids and dt - ld <= np.timedelta64(max_gap_days, "D"):
                miss += v
                n += 1
        rows.append((t, pd.Timestamp(g[date]), n, *miss))
    return pd.DataFrame(rows, columns=[team, date, "miss_n"] + [f"miss_{c}" for c in value_cols]).drop_duplicates([team, date])


def rank_within(df, by, col, ascending=False):
    return df.groupby(by)[col].rank(ascending=ascending, method="min")


# --------------------------------------------------------------------------- modelling
class StatModel:
    """Gradient-boosted regressor plus an empirical residual distribution.

    Residuals are stored scaled by sqrt(pred + 1) so a 30-point scorer gets a wider
    distribution than a 6-point scorer, which is how counting stats actually behave.
    """

    def __init__(self, target, features, loss="poisson"):
        self.target, self.features, self.loss = target, list(features), loss
        self.model = HistGradientBoostingRegressor(
            loss=loss, learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=30, random_state=7,
        )
        self.resid = None

    def _scale(self, pred):
        return np.sqrt(np.clip(pred, 0, None) + 1.0) if self.loss == "poisson" else np.ones_like(pred)

    def fit(self, df):
        y = df[self.target].astype(float)
        if self.loss == "poisson":
            y = y.clip(lower=0)
        self.model.fit(df[self.features], y)
        return self

    def predict(self, df):
        return self.model.predict(df[self.features])

    def set_residuals(self, df, pred):
        r = (df[self.target].values - pred) / self._scale(pred)
        self.resid = np.sort(r[np.isfinite(r)])

    def prob_over(self, pred, line):
        """P(actual > line) for each row, using the stored residual distribution."""
        pred, line = np.asarray(pred, float), np.asarray(line, float)
        scale = self._scale(pred)
        # threshold residual needed to beat the line
        need = (line - pred) / scale
        idx = np.searchsorted(self.resid, need, side="right")
        return 1.0 - idx / len(self.resid)


class ResidDist:
    """Just the outcome distribution of a StatModel (enough to score a line); used by the cloud app."""

    def __init__(self, resid, loss):
        self.resid, self.loss = np.sort(np.asarray(resid, float)), loss

    _scale = StatModel._scale
    prob_over = StatModel.prob_over


def save(obj, name):
    joblib.dump(obj, MODELS / f"{name}.joblib")


def load(name):
    return joblib.load(MODELS / f"{name}.joblib")


def prop_line(x):
    """Sportsbook-style half-point line nearest a baseline (e.g. 23.4 -> 23.5)."""
    return np.floor(np.asarray(x, float)) + 0.5


def payout(odds=STD_ODDS):
    return 100 / -odds if odds < 0 else odds / 100


def pick_backtest(p_over, actual, line, thresholds=(0.55, 0.60, 0.65)):
    """Hit rate / ROI when betting the side the model favours above a confidence level."""
    p_over, actual, line = map(lambda a: np.asarray(a, float), (p_over, actual, line))
    push = actual == line
    rows = []
    for t in thresholds:
        over = (p_over >= t) & ~push
        under = (p_over <= 1 - t) & ~push
        wins = (over & (actual > line)).sum() + (under & (actual < line)).sum()
        n = over.sum() + under.sum()
        hit = wins / n if n else math.nan
        roi = (wins * payout() - (n - wins)) / n if n else math.nan
        rows.append({"strategy": f"model, conf>={t:.2f}", "bets": str(int(n)), "overs": str(int(over.sum())),
                     "hit_rate": hit, "roi_at_-110": roi})
    # Dumb baselines so the model's numbers have something honest to beat.
    for side, win in (("always OVER", actual > line), ("always UNDER", actual < line)):
        n = (~push).sum()
        w = (win & ~push).sum()
        rows.append({"strategy": side, "bets": str(int(n)), "overs": str(int(n)) if side == "always OVER" else "0",
                     "hit_rate": w / n, "roi_at_-110": (w * payout() - (n - w)) / n})
    return pd.DataFrame(rows)


def calibration(p_over, actual, line, bins=(0, .3, .4, .45, .5, .55, .6, .7, 1)):
    df = pd.DataFrame({"p": p_over, "hit": (np.asarray(actual) > np.asarray(line)).astype(float)})
    df = df[np.asarray(actual) != np.asarray(line)]
    df["bin"] = pd.cut(df["p"], bins)
    return df.groupby("bin", observed=True).agg(n=("hit", "size"), predicted=("p", "mean"), actual=("hit", "mean"))


def fmt(df, floatfmt=".2f"):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return df.to_string(index=False)
