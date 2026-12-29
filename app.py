"""Edge Finder - Streamlit dashboard for the NBA/NFL betting models.

Run:  ~/.venvs/sportsbet/bin/streamlit run app.py
"""
from __future__ import annotations

import html
import io
import json
import os
import tempfile
import time
import warnings
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from sportsbet import common as SC
from sportsbet import nba, nfl
from sportsbet.injuries import norm as name_norm
from sportsbet.config import DATA, MODELS, NBA_CURRENT, NFL_CURRENT, RAW, REPORTS

warnings.filterwarnings("ignore")

GREEN, RED, BLUE, AMBER, MUTED = "#22c55e", "#ef4444", "#38bdf8", "#f59e0b", "#94a3b8"
BREAKEVEN = 110 / 210  # hit rate needed to break even at -110
STATS = {"NBA": nba.TARGETS, "NFL": list(nfl.TARGETS)}
LINES_FILE = DATA / "my_lines.csv"

st.set_page_config(page_title="Edge Finder", page_icon="🎯", layout="wide")


def _secret(key, default=None):
    try:
        return st.secrets.get(key, os.environ.get(key, default))
    except Exception:  # noqa: BLE001 - no secrets.toml locally
        return os.environ.get(key, default)


# View-only mode = Streamlit Cloud: no scraping/training, read the bundle your Mac publishes.
VIEW_ONLY = (str(_secret("VIEW_ONLY", "")).lower() in ("1", "true", "yes")
             or not ((MODELS / "nba.joblib").exists() or (MODELS / "nfl.joblib").exists()))
DATA_URL = _secret("DATA_URL", "https://raw.githubusercontent.com/BenLovesPython/Sports-Betting-Python/data")
PUB_DIR = Path(tempfile.gettempdir()) / "edge_finder_published"


@st.cache_data(ttl=600, show_spinner="Downloading the latest picks...")
def fetch_published():
    """Download the bundle from the repo's `data` branch (refreshes every 10 min)."""
    PUB_DIR.mkdir(exist_ok=True)
    tok = _secret("GITHUB_TOKEN")  # only needed if the repo is private
    hdr = {"Authorization": f"token {tok}"} if tok else {}
    r = requests.get(f"{DATA_URL}/manifest.json", headers=hdr, timeout=30)
    r.raise_for_status()
    man = r.json()
    for name in man["files"]:
        fr = requests.get(f"{DATA_URL}/{name}", headers=hdr, timeout=60)
        fr.raise_for_status()
        (PUB_DIR / name).write_bytes(fr.content)
    return man


MANIFEST = {}
if VIEW_ONLY:
    try:
        MANIFEST = fetch_published()
        # Every reader below caches its result. When a NEW bundle arrives, drop those caches
        # (otherwise the server keeps showing the first bundle it ever loaded).
        import sportsbet as _pkg
        seen = getattr(_pkg, "_published_version", None)
        if seen != MANIFEST["updated"]:
            if seen is not None:
                st.cache_data.clear()
                st.cache_resource.clear()
                MANIFEST = fetch_published()
            _pkg._published_version = MANIFEST["updated"]
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't download the published picks from {DATA_URL} ({type(e).__name__}). "
                 "Run `python sportsbet.py publish` on your Mac.")
        st.stop()

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1500px;}
h1, h2, h3 {letter-spacing: -0.02em;}
.hero {display:flex; align-items:baseline; gap:14px; margin-bottom:4px;}
.hero h1 {margin:0; font-size:2.1rem;}
.hero span {color:#94a3b8;}
.card {background:linear-gradient(150deg,#141b2b 0%,#0e1420 100%); border:1px solid #1f2a3d;
       border-radius:14px; padding:14px 16px; height:100%; transition:border-color .15s;}
.card:hover {border-color:#334155;}
.card .top {display:flex; justify-content:space-between; align-items:center;}
.card .name {font-weight:650; font-size:1.02rem;}
.card .meta {color:#94a3b8; font-size:.8rem; margin-top:2px;}
.card .pick {font-size:1.35rem; font-weight:750; margin:10px 0 4px;}
.card .proj {color:#cbd5e1; font-size:.85rem;}
.card .why {color:#94a3b8; font-size:.76rem; margin-top:8px; line-height:1.35;}
.badge {padding:3px 9px; border-radius:999px; font-size:.75rem; font-weight:700;}
.b-over {background:rgba(34,197,94,.15); color:#4ade80; border:1px solid rgba(34,197,94,.35);}
.b-under {background:rgba(239,68,68,.13); color:#f87171; border:1px solid rgba(239,68,68,.35);}
.b-book {background:rgba(56,189,248,.13); color:#7dd3fc; border:1px solid rgba(56,189,248,.35); margin-left:6px;}
.b-inj {background:rgba(245,158,11,.13); color:#fbbf24; border:1px solid rgba(245,158,11,.35); margin-left:6px;}
.score {display:flex; justify-content:center; align-items:center; gap:28px; padding:18px; margin-bottom:6px;
        background:linear-gradient(150deg,#141b2b 0%,#0e1420 100%); border:1px solid #1f2a3d; border-radius:16px;}
.score .tm {text-align:center; min-width:150px;}
.score .abbr {font-size:1.9rem; font-weight:800; letter-spacing:-.02em;}
.score .pts {font-size:2.6rem; font-weight:800; color:#e5e7eb;}
.score .sub {color:#94a3b8; font-size:.8rem;}
.score .mid {text-align:center; color:#94a3b8; font-size:.85rem; line-height:1.6;}
.inj-row {font-size:.84rem; padding:6px 0; border-bottom:1px solid #1f2a3d;}
.inj-out {color:#f87171; font-weight:700;} .inj-q {color:#fbbf24; font-weight:700;} .inj-p {color:#4ade80; font-weight:700;}
.bar {height:6px; background:#1e293b; border-radius:4px; margin-top:10px; overflow:hidden;}
.bar > div {height:100%; border-radius:4px;}
div[data-testid="stMetric"] {background:#121826; border:1px solid #1f2a3d; border-radius:12px; padding:12px 16px;}
div[data-testid="stMetricLabel"] p {color:#94a3b8;}
.note {background:rgba(245,158,11,.08); border:1px solid rgba(245,158,11,.3); color:#fcd34d;
       border-radius:10px; padding:10px 14px; font-size:.85rem;}
.status-row {font-size:.8rem; color:#94a3b8; line-height:1.7;}
.dot {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px;}
</style>
""", unsafe_allow_html=True)


# ============================================================================ task runner
class _LiveLog(io.TextIOBase):
    """File-like object that streams printed output into a Streamlit code block."""

    def __init__(self, placeholder):
        self.ph, self.buf, self.last = placeholder, [], 0.0

    def write(self, s):
        self.buf.append(s)
        if time.time() - self.last > 0.4:
            self.render()
        return len(s)

    def render(self):
        self.ph.code("".join(self.buf)[-5000:] or "starting...", language="text")
        self.last = time.time()

    def flush(self):
        pass


def run_task(title, steps):
    with st.status(title, expanded=True) as status:
        log = _LiveLog(st.empty())
        t0 = time.time()
        try:
            with redirect_stdout(log), redirect_stderr(log):
                for label, fn in steps:
                    print(f"\n▶ {label}")
                    fn()
            log.render()
            status.update(label=f"{title}: done in {time.time() - t0:.0f}s", state="complete", expanded=False)
        except BaseException as e:  # noqa: BLE001 - also catches SystemExit from the CLI helpers
            print(f"\nERROR: {type(e).__name__}: {e}")
            log.render()
            status.update(label=f"{title}: failed", state="error", expanded=True)
    st.cache_data.clear()
    st.cache_resource.clear()


def steps_for(action, sports, days=1, lines=None):
    mods = {"NBA": nba, "NFL": nfl}
    out = []
    for s in sports:
        m = mods[s]
        if action in ("fetch", "full"):
            out.append((f"{s}: downloading latest data", m.fetch))
        if action in ("train", "full"):
            out.append((f"{s}: training + backtesting models", m.train))
        if action in ("predict", "full"):
            if s == "NBA":
                out.append((f"{s}: scoring upcoming games", lambda: nba.predict(lines=lines, days=days)))
            else:
                out.append((f"{s}: scoring upcoming games", lambda: nfl.predict(lines=lines)))
    return out


# ============================================================================ data access
def _latest(pattern):
    files = sorted(REPORTS.glob(pattern))
    return files[-1] if files else None


def report_file(sport, kind):
    if VIEW_ONLY:
        f = PUB_DIR / f"{sport.lower()}_{kind}.csv"
        return f if f.exists() else None
    return _latest(f"{sport.lower()}_{kind}_*.csv")


def published_at():
    if not MANIFEST:
        return None
    # Shown in Eastern time (the cloud server runs on UTC).
    return datetime.fromisoformat(MANIFEST["updated"]).astimezone(ZoneInfo("America/New_York"))


@st.cache_data(show_spinner=False)
def load_props(sport):
    f = report_file(sport, "props")
    if f is None:
        return pd.DataFrame(), None
    df = pd.read_csv(f)
    df["sport"] = sport
    return df, (f"{published_at():%b %d %H:%M}" if VIEW_ONLY else f.stem.split("_")[-1])


@st.cache_data(show_spinner=False)
def load_teams(sport):
    f = report_file(sport, "teams")
    return pd.read_csv(f) if f else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_injuries(sport):
    f = report_file(sport, "injuries")
    return pd.read_csv(f).fillna("") if f else pd.DataFrame(columns=["player", "team", "designation", "comment", "out"])


def game_index(sports):
    """One row per upcoming game across sports, with a searchable label."""
    rows = []
    for s in sports:
        t = load_teams(s)
        if t.empty or "game" not in t.columns:
            continue
        if s == "NBA":
            g = t[t["HOME"] == 1].assign(home=lambda d: d["TEAM"], away=lambda d: d["OPP"])
        else:
            g = t.rename(columns={"home_team": "home", "away_team": "away"})
        for _, r in g.iterrows():
            d = pd.Timestamp(r["date"])
            when = f"{d:%a %b %d}" + (f" · {r['tipoff']}" if s == "NBA" and pd.notna(r.get("tipoff")) else
                                      f" · {str(r.get('tipoff', '')).split(' ')[-1]}")
            rows.append({"sport": s, "game": r["game"], "date": d, "home": r["home"], "away": r["away"],
                         "label": f"{s} · {r['game']} · {when}"})
    df = pd.DataFrame(rows, columns=["sport", "game", "date", "home", "away", "label"])
    return df.sort_values(["date", "sport", "game"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_csv(name):
    f = (PUB_DIR if VIEW_ONLY else REPORTS) / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


@st.cache_resource(show_spinner="Loading game logs...")
def nba_logs():
    if VIEW_ONLY:
        return pd.read_parquet(PUB_DIR / "nba_logs.parquet")
    p, t, pos = nba._prep_logs()
    return p


@st.cache_resource(show_spinner="Loading game logs...")
def nfl_logs():
    if VIEW_ONLY:
        return pd.read_parquet(PUB_DIR / "nfl_logs.parquet")
    ps, sch = nfl._prep()
    return ps


def player_log(sport, name):
    if sport == "NBA":
        p = nba_logs()
        d = p[p["PLAYER_NAME"] == name].sort_values("date")
        return d.rename(columns={"OPP": "opp"}).assign(label=d["date"].dt.strftime("%b %d") + " " + d["MATCHUP"].str[-7:])
    ps = nfl_logs()
    d = ps[ps["player_display_name"] == name].sort_values("date")
    return d.rename(columns={"opponent_team": "opp"}).assign(
        label=d["season"].astype(str) + " W" + d["week"].astype(str) + " " + np.where(d["home"] == 1, "vs ", "@ ") + d["opponent_team"])


@st.cache_resource(show_spinner=False)
def nba_matchups():
    if VIEW_ONLY:
        return pd.read_parquet(PUB_DIR / "nba_matchups.parquet")
    return nba._load("matchups")


def defender_table(name, opp):
    p = nba_logs()
    m = nba_matchups()
    row = p[p["PLAYER_NAME"] == name]
    if row.empty:
        return pd.DataFrame()
    pid = row["PLAYER_ID"].iloc[-1]
    cur = p[p["SEASON"] == NBA_CURRENT].sort_values("date").drop_duplicates("PLAYER_ID", keep="last")
    roster = cur[cur["TEAM"] == opp]["PLAYER_ID"]
    mm = m[(m["OFF_PLAYER_ID"] == pid) & (m["DEF_PLAYER_ID"].isin(roster))]
    if mm.empty:
        return pd.DataFrame()
    allm = m[m["OFF_PLAYER_ID"] == pid][["PLAYER_PTS", "PARTIAL_POSS"]].sum()
    norm = 100 * allm["PLAYER_PTS"] / allm["PARTIAL_POSS"]
    g = mm.groupby("DEF_PLAYER_NAME")[["GP", "PARTIAL_POSS", "PLAYER_PTS", "MATCHUP_FGM", "MATCHUP_FGA"]].sum()
    g = g[g["PARTIAL_POSS"] >= 10]
    g["Pts/100"] = 100 * g["PLAYER_PTS"] / g["PARTIAL_POSS"]
    g["vs normal"] = g["Pts/100"] - norm
    g["FG%"] = g["MATCHUP_FGM"] / g["MATCHUP_FGA"].replace(0, np.nan)
    g = g.reset_index().rename(columns={"DEF_PLAYER_NAME": "Defender", "PARTIAL_POSS": "Possessions", "PLAYER_PTS": "Pts"})
    return g[["Defender", "GP", "Possessions", "Pts", "Pts/100", "vs normal", "FG%"]].sort_values("Possessions", ascending=False)


@st.cache_data(show_spinner=False)
def defense_by_position(sport, stat, window):
    if sport == "NBA":
        p = nba_logs()
        p = p[p["SEASON"] == NBA_CURRENT]
        a = p.groupby(["GAME_ID", "date", "OPP", "POS"])[stat].sum().reset_index()
        team, pos = "OPP", "POS"
    else:
        ps = nfl_logs()
        ps = ps[ps["season"] == NFL_CURRENT]
        a = ps.groupby(["game_id", "date", "opponent_team", "position"])[stat].sum().reset_index()
        team, pos = "opponent_team", "position"
    a = a.sort_values("date").groupby([team, pos]).tail(window)
    return a.groupby([team, pos])[stat].mean().unstack(pos)


def file_age(path):
    if not path or not Path(path).exists():
        return None
    return datetime.fromtimestamp(Path(path).stat().st_mtime)


def age_seconds(ts):
    return (datetime.now(ts.tzinfo) - ts).total_seconds()


def ago(ts):
    if ts is None:
        return "never"
    s = age_seconds(ts)
    if s < 3600:
        return f"{int(s // 60)} min ago"
    if s < 86400:
        return f"{int(s // 3600)} h ago"
    return f"{int(s // 86400)} d ago"


def style_fig(fig, h=360):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, system-ui, sans-serif", size=12),
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(gridcolor="#1e293b")
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


# ============================================================================ bet slip
if "slip" not in st.session_state:
    st.session_state.slip = []


def add_to_slip(r):
    key = (r["sport"], r["PLAYER_NAME"], r["stat"])
    if key not in {(s["sport"], s["PLAYER_NAME"], s["stat"]) for s in st.session_state.slip}:
        st.session_state.slip.append({k: r[k] for k in ("sport", "PLAYER_NAME", "TEAM", "OPP", "stat", "pick",
                                                        "line", "proj", "confidence")})
        st.toast(f"Added {r['PLAYER_NAME']} {r['pick']} {r['line']} {r['stat']}", icon="✅")


# ============================================================================ sidebar
with st.sidebar:
    st.markdown("## 🎯 Edge Finder")
    st.caption("NBA + NFL outlier model")
    sports = st.multiselect("Sports", ["NBA", "NFL"], default=["NBA", "NFL"])
    do_predict = do_fetch = do_train = do_full = False
    days = 1
    if VIEW_ONLY:
        pub = published_at()
        fresh = pub and age_seconds(pub) < 26 * 3600
        st.markdown(f"<div class='status-row'><span class='dot' style='background:{GREEN if fresh else AMBER}'></span>"
                    f"Picks published <b>{ago(pub)}</b> ({pub:%a %b %d, %-I:%M %p} ET)<br>Updates daily at noon from the home computer</div>",
                    unsafe_allow_html=True)
        if st.button("🔄 Check for new picks", width="stretch"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
    else:
        days = st.slider("NBA days ahead", 0, 3, 1, help="0 = today only")
        st.markdown("#### Run")
        c1, c2 = st.columns(2)
        do_predict = c1.button("🎯 Picks", width="stretch", type="primary",
                               help="Score upcoming games with the trained models (~1-2 min)")
        do_fetch = c2.button("🔄 Data", width="stretch", help="Download the latest stats (~1 min)")
        c3, c4 = st.columns(2)
        do_train = c3.button("🧠 Train", width="stretch", help="Retrain + backtest (~4 min)")
        do_full = c4.button("⚡ All", width="stretch", help="Data → train → picks")
        if st.button("☁️ Publish to cloud", width="stretch", help="Push the current picks to the online dashboard"):
            from sportsbet import publish
            run_task("Publishing", [("Publishing picks bundle", publish.publish)])

    st.markdown("#### Status" if not VIEW_ONLY else "")
    rows = []
    for s, mod_file, cur in ((("NBA", "nba", f"nba_player_{NBA_CURRENT}"), ("NFL", "nfl", f"nfl_player_{NFL_CURRENT}"))
                             if not VIEW_ONLY else ()):
        data_t = file_age(RAW / f"{cur}.parquet")
        model_t = file_age(MODELS / f"{mod_file}.joblib")
        pick_t = file_age(_latest(f"{mod_file}_props_*.csv"))
        fresh = pick_t and (datetime.now() - pick_t).total_seconds() < 86400
        dot = GREEN if fresh else AMBER
        rows.append(f"<span class='dot' style='background:{dot}'></span><b>{s}</b> · data {ago(data_t)} · "
                    f"model {ago(model_t)} · picks {ago(pick_t)}")
    if rows:
        st.markdown("<div class='status-row'>" + "<br>".join(rows) + "</div>", unsafe_allow_html=True)

    st.markdown("#### 🧾 Bet slip")
    if st.session_state.slip:
        slip = pd.DataFrame(st.session_state.slip)
        for i, r in slip.iterrows():
            a, b = st.columns([5, 1])
            a.markdown(f"<div style='font-size:.82rem'><b>{html.escape(r['PLAYER_NAME'])}</b><br>"
                       f"<span style='color:{GREEN if r['pick'] == 'OVER' else RED}'>{r['pick']} {r['line']}</span> "
                       f"{r['stat']} · {r['confidence']:.0%}</div>", unsafe_allow_html=True)
            if b.button("✕", key=f"rm{i}"):
                st.session_state.slip.pop(i)
                st.rerun()
        st.download_button("Download slip", slip.to_csv(index=False), "bet_slip.csv", width="stretch")
    else:
        st.caption("Click a pick, then **Add to slip**.")

# Tasks run before any data is loaded so the page shows fresh results right after.
if do_fetch:
    run_task("Downloading data", steps_for("fetch", sports))
if do_train:
    run_task("Training models", steps_for("train", sports))
if do_predict:
    run_task("Generating picks", steps_for("predict", sports, days))
if do_full:
    run_task("Full run", steps_for("full", sports, days))


# ============================================================================ header
props_all, stamps = [], []
for s in sports:
    d, stamp = load_props(s)
    if not d.empty:
        props_all.append(d)
        stamps.append(f"{s} {stamp}")
props = pd.concat(props_all, ignore_index=True) if props_all else pd.DataFrame()

# ---- your sportsbook lines, scored in-app (works in the cloud too)
if "lines_df" not in st.session_state:
    st.session_state.lines_df = (pd.read_csv(LINES_FILE) if (LINES_FILE.exists() and not VIEW_ONLY)
                                 else pd.DataFrame(columns=["sport", "player", "stat", "line"]))


def apply_lines(props, lines):
    lines = lines.dropna()
    if props.empty or lines.empty:
        return props
    props = props.copy()
    lk = {(str(r["sport"]).upper(), name_norm(r["player"]), str(r["stat"]).upper()): float(r["line"])
          for _, r in lines.iterrows()}
    keys = list(zip(props["sport"].str.upper(), props["PLAYER_NAME"].map(name_norm), props["stat"].str.upper()))
    hit = np.array([k in lk for k in keys])
    if not hit.any():
        return props
    props.loc[hit, "line"] = [lk[k] for k, h in zip(keys, hit) if h]
    props.loc[hit, "line_src"] = "book"
    for (sp, stt), idx in props[hit].groupby(["sport", "stat"]).groups.items():
        m = _bundle(sp)[stt]
        props.loc[idx, "p_over"] = m.prob_over(props.loc[idx, "proj"].values, props.loc[idx, "line"].values)
    props.loc[hit, "pick"] = np.where(props.loc[hit, "p_over"] >= 0.5, "OVER", "UNDER")
    props.loc[hit, "confidence"] = np.maximum(props.loc[hit, "p_over"], 1 - props.loc[hit, "p_over"])
    props.loc[hit, "edge"] = props.loc[hit, "proj"] - props.loc[hit, "line"]
    return props


st.markdown(f"<div class='hero'><h1>Edge Finder</h1><span>{' · '.join(stamps) or 'no picks yet'}</span></div>",
            unsafe_allow_html=True)

if props.empty:
    st.info("No picks yet. Click **⚡ All** in the sidebar (first run takes ~6 minutes) or **🎯 Picks** if models are trained.")
    st.stop()


# ============================================================================ player detail panel
def player_panel(r, key):
    sport, name, stat = r["sport"], r["PLAYER_NAME"], r["stat"]
    line = float(r["line"])
    log = player_log(sport, name)
    if log.empty or stat not in log.columns:
        st.warning("No game log found for this player.")
        return
    recent = log.tail(15)
    vals = recent[stat].astype(float)

    head, btn = st.columns([5, 1])
    side_col = GREEN if r["pick"] == "OVER" else RED
    head.markdown(f"### {html.escape(name)} <span style='color:#94a3b8;font-size:1rem'>· {r['TEAM']} vs {r['OPP']}</span>"
                  f"<br><span style='color:{side_col};font-weight:700'>{r['pick']} {line:g} {stat}</span>"
                  f" <span style='color:#94a3b8'>· model {r['proj']:.1f} · {r['confidence']:.0%} confidence</span>",
                  unsafe_allow_html=True)
    if btn.button("➕ Add to slip", key=f"add_{key}", width="stretch"):
        add_to_slip(r)
    if isinstance(r.get("injury"), str) and r["injury"]:
        st.warning(f"Injury status: **{r['injury']}**. Check news before betting.", icon="⚠️")
    if isinstance(r.get("teammates_out"), str) and r["teammates_out"]:
        st.caption(f"Teammates out tonight: {r['teammates_out']} (already factored into the projection)")

    allv = log[stat].astype(float)
    season = log[log["SEASON"] == NBA_CURRENT] if sport == "NBA" else log[log["season"] == NFL_CURRENT]
    vs = log[log["opp"] == r["OPP"]]
    m = st.columns(5)
    m[0].metric("Model projection", f"{r['proj']:.1f}", f"{r['proj'] - line:+.1f} vs line")
    m[1].metric("Last 5 avg", f"{allv.tail(5).mean():.1f}")
    m[2].metric("Over line, last 10", f"{(allv.tail(10) > line).mean():.0%}")
    m[3].metric("Over line, this season", f"{(season[stat] > line).mean():.0%}" if len(season) else "-")
    m[4].metric(f"Avg vs {r['OPP']}", f"{vs[stat].mean():.1f}" if len(vs) else "-", f"{len(vs)} games")

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_bar(x=recent["label"], y=vals, marker_color=[GREEN if v > line else RED for v in vals],
                    hovertemplate="%{x}<br>%{y}<extra></extra>", name=stat)
        fig.add_hline(y=line, line_dash="dash", line_color="#e5e7eb", annotation_text=f"line {line:g}",
                      annotation_position="top left")
        fig.add_hline(y=r["proj"], line_dash="dot", line_color=BLUE, annotation_text=f"model {r['proj']:.1f}",
                      annotation_position="bottom left")
        fig.update_layout(title=f"Last {len(recent)} games: {stat}", showlegend=False)
        st.plotly_chart(style_fig(fig, 330), width="stretch", key=f"chart_{key}")
    with right:
        # Distribution of outcomes implied by the model, vs the line.
        model = _bundle(sport)[stat]
        sims = r["proj"] + model.resid * model._scale(np.array([r["proj"]]))
        sims = np.clip(sims, 0, None)
        fig = go.Figure()
        fig.add_histogram(x=sims, nbinsx=40, marker_color=BLUE, opacity=0.75, name="model outcomes")
        fig.add_vline(x=line, line_dash="dash", line_color="#e5e7eb", annotation_text=f"line {line:g}")
        fig.update_layout(title=f"Model outcome range: P(over) {r['p_over']:.0%}", showlegend=False)
        st.plotly_chart(style_fig(fig, 330), width="stretch", key=f"dist_{key}")

    if isinstance(r.get("why"), str) and r["why"]:
        st.caption("Why: " + r["why"])

    t1, t2 = st.columns(2)
    with t1:
        st.markdown(f"**History vs {r['OPP']}**")
        cols = ["label", stat] + (["MIN"] if sport == "NBA" else [])
        st.dataframe(vs.tail(8)[cols].iloc[::-1].rename(columns={"label": "Game"}), hide_index=True,
                     width="stretch", height=250)
    with t2:
        if sport == "NBA":
            st.markdown(f"**vs current {r['OPP']} defenders** (tracked possessions since 2017-18)")
            dt = defender_table(name, r["OPP"])
            if dt.empty:
                st.caption("No defender tracking data for this matchup.")
            else:
                st.dataframe(dt, hide_index=True, width="stretch", height=250, column_config={
                    "Possessions": st.column_config.NumberColumn(format="%.0f"),
                    "Pts/100": st.column_config.NumberColumn(format="%.1f"),
                    "vs normal": st.column_config.NumberColumn(format="%+.1f", help="Pts/100 vs his rate against everyone"),
                    "FG%": st.column_config.NumberColumn(format="%.3f")})
        else:
            st.markdown("**Recent usage**")
            use = [c for c in ("targets", "target_share", "carries", "carry_share", "attempts") if c in log.columns]
            st.dataframe(log.tail(8)[["label"] + use].iloc[::-1].rename(columns={"label": "Game"}), hide_index=True,
                         width="stretch", height=250,
                         column_config={c: st.column_config.NumberColumn(format="%.2f") for c in use if "share" in c})


@st.cache_resource(show_spinner=False)
def _bundle(sport):
    if VIEW_ONLY:
        z = np.load(PUB_DIR / f"{sport.lower()}_resid.npz")
        loss = MANIFEST["loss"][sport.lower()]
        return {k: SC.ResidDist(z[k], loss[k]) for k in z.files}
    return SC.load(sport.lower())


# ============================================================================ tabs
props = apply_lines(props, st.session_state.lines_df)
tab_picks, tab_gc, tab_player, tab_games, tab_def, tab_perf, tab_lines = st.tabs(
    ["🎯 Best picks", "🏟️ Game center", "🔍 Player deep dive", "📋 All games", "🛡️ Defense vs position",
     "📈 Model performance", "✍️ My lines"])
GAMES = game_index(sports)
for col in ("game", "injury", "teammates_out"):
    if col not in props.columns:
        props[col] = ""
props[["injury", "teammates_out"]] = props[["injury", "teammates_out"]].fillna("")

# ---------------------------------------------------------------------------- picks
with tab_picks:
    game_opts = ["All games"] + GAMES["label"].tolist()
    gsel = st.selectbox("🏟️ Game", game_opts, key="picks_game",
                        help="Type a team (e.g. 'BOS' or 'KC') to jump to its game")
    f1, f2, f3, f4, f5 = st.columns([2.2, 1.6, 1, 1.3, 1.6])
    all_stats = sorted(props["stat"].unique())
    stats_sel = f1.multiselect("Stats", all_stats, placeholder="All stats")
    min_conf = f2.slider("Min confidence", 0.50, 0.95, 0.65, 0.01)
    side = f3.selectbox("Side", ["All", "OVER", "UNDER"])
    src = f4.selectbox("Lines", ["All", "Book lines only", "Proxy only"],
                       help="Book = lines you entered in 'My lines'. Proxy = recent average rounded to .5")
    search = f5.text_input("Search player / team", "")

    hide_q = st.toggle("Hide questionable players", value=False,
                       help="Players listed Out/Doubtful are already removed. This also hides Questionable / game-time decisions.")
    v = props.copy()
    if gsel != "All games":
        gr = GAMES[GAMES["label"] == gsel].iloc[0]
        v = v[(v["sport"] == gr["sport"]) & (v["game"] == gr["game"])]
    if hide_q:
        v = v[v["injury"] == ""]
    if stats_sel:
        v = v[v["stat"].isin(stats_sel)]
    v = v[v["confidence"] >= min_conf]
    if side != "All":
        v = v[v["pick"] == side]
    if src == "Book lines only":
        v = v[v["line_src"] == "book"]
    elif src == "Proxy only":
        v = v[v["line_src"] != "book"]
    if search:
        q = search.lower()
        v = v[v["PLAYER_NAME"].str.lower().str.contains(q) | v["TEAM"].str.lower().eq(q) | v["OPP"].str.lower().eq(q)]
    v = v.sort_values("confidence", ascending=False).reset_index(drop=True)

    k = st.columns(5)
    k[0].metric("Picks passing filters", f"{len(v):,}", f"of {len(props):,} scored")
    k[1].metric("Avg confidence", f"{v['confidence'].mean():.0%}" if len(v) else "-")
    k[2].metric("Overs / Unders", f"{(v['pick'] == 'OVER').sum()} / {(v['pick'] == 'UNDER').sum()}")
    k[3].metric("Players covered", f"{v['PLAYER_NAME'].nunique()}")
    k[4].metric("Book lines scored", f"{(props['line_src'] == 'book').sum()}")

    if (v["line_src"] != "book").any():
        st.markdown("<div class='note'>⚠️ Most lines here are <b>proxy</b> lines (the player's recent average). "
                    "Unders win often against those because scoring is right-skewed. Enter real sportsbook lines in "
                    "<b>✍️ My lines</b> for picks you can actually bet.</div>", unsafe_allow_html=True)
        st.write("")

    # Top cards
    top = v.head(8)
    for chunk in range(0, len(top), 4):
        cols = st.columns(4)
        for c, (_, r) in zip(cols, top.iloc[chunk:chunk + 4].iterrows()):
            over = r["pick"] == "OVER"
            color = GREEN if over else RED
            book = "<span class='badge b-book'>BOOK</span>" if r["line_src"] == "book" else ""
            if r["injury"]:
                book += f"<span class='badge b-inj' title='{html.escape(r['injury'])}'>⚠️ {html.escape(r['injury'].split(' ')[0])}</span>"
            c.markdown(f"""
            <div class='card'>
              <div class='top'><div class='name'>{html.escape(r['PLAYER_NAME'])}</div>
                <div><span class='badge {"b-over" if over else "b-under"}'>{r['confidence']:.0%}</span>{book}</div></div>
              <div class='meta'>{r['sport']} · {r['TEAM']} vs {r['OPP']} · {r.get('POS', '')}</div>
              <div class='pick' style='color:{color}'>{r['pick']} {r['line']:g} <span style='font-size:.9rem;color:#cbd5e1'>{r['stat']}</span></div>
              <div class='proj'>Model {r['proj']:.1f} · edge {r['edge']:+.1f}</div>
              <div class='bar'><div style='width:{(r['confidence'] - 0.5) * 200:.0f}%;background:{color}'></div></div>
              <div class='why'>{html.escape(str(r['why']) if pd.notna(r['why']) else '')}</div>
            </div>""", unsafe_allow_html=True)
        st.write("")

    st.markdown("#### All picks: click a row to see the breakdown")
    table = v[["sport", "game", "PLAYER_NAME", "TEAM", "stat", "pick", "line", "proj", "edge", "confidence",
               "injury", "line_src", "why"]]
    ev = st.dataframe(
        table, hide_index=True, width="stretch", height=420, on_select="rerun",
        selection_mode="single-row", key="picks_table",
        column_config={
            "PLAYER_NAME": st.column_config.TextColumn("Player", width="medium"),
            "sport": st.column_config.TextColumn("", width="small"),
            "line": st.column_config.NumberColumn("Line", format="%.1f"),
            "proj": st.column_config.NumberColumn("Model", format="%.1f"),
            "edge": st.column_config.NumberColumn("Edge", format="%+.1f"),
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.5, max_value=1.0, format="percent"),
            "line_src": st.column_config.TextColumn("Line src", width="small"),
            "game": st.column_config.TextColumn("Game", width="small"),
            "injury": st.column_config.TextColumn("Status", width="small"),
            "why": st.column_config.TextColumn("Why", width="large"),
        })
    sel = ev.selection.rows if ev and ev.selection else []
    if sel:
        st.divider()
        player_panel(v.iloc[sel[0]], "picks")

# ---------------------------------------------------------------------------- game center
def _inj_html(df, team):
    d = df[df["team"] == team]
    if d.empty:
        return "<div class='inj-row' style='color:#94a3b8'>No injuries listed</div>"
    order = {True: 0, False: 1}
    d = d.assign(_o=d["out"].map(order)).sort_values(["_o", "player"])
    out = []
    for _, r in d.iterrows():
        des = str(r["designation"])
        cls = "inj-out" if str(r["out"]) == "True" else ("inj-p" if des == "Probable" else "inj-q")
        out.append(f"<div class='inj-row'><b>{html.escape(r['player'])}</b> <span style='color:#94a3b8'>{html.escape(str(r.get('position', '')))}</span>"
                   f" · <span class='{cls}'>{html.escape(des)}</span><br><span style='color:#94a3b8;font-size:.76rem'>"
                   f"{html.escape(str(r['comment'])[:140])}</span></div>")
    return "".join(out)


with tab_gc:
    if GAMES.empty:
        st.info("No upcoming games yet. Click 🎯 Picks in the sidebar.")
    else:
        avail_sports = list(dict.fromkeys(GAMES["sport"]))
        gs = st.segmented_control("Sport", avail_sports, default=avail_sports[0], key="gc_sport") or avail_sports[0]
        gl = GAMES[GAMES["sport"] == gs].copy()
        gl["short"] = gl["game"] + " · " + gl["date"].dt.strftime("%a")
        pick_short = st.pills("Pick a game", gl["short"].tolist(), default=gl["short"].iloc[0], key=f"gc_pill_{gs}") \
            or gl["short"].iloc[0]
        gr = gl[gl["short"] == pick_short].iloc[0]
        away, home = gr["away"], gr["home"]
        teams_df = load_teams(gs)
        inj = load_injuries(gs)

        if gs == "NBA":
            h = teams_df[(teams_df["game"] == gr["game"]) & (teams_df["HOME"] == 1)].iloc[0]
            a = teams_df[(teams_df["game"] == gr["game"]) & (teams_df["HOME"] == 0)].iloc[0]
            away_pts, home_pts = h["opp_proj"], h["proj_pts"]
            mid = (f"{gr['date']:%a %b %d} · {h['tipoff']}<br><b style='color:#e5e7eb'>Total {h['proj_total']:.1f}</b>"
                   f"<br>{home if h['proj_margin'] > 0 else away} by {abs(h['proj_margin']):.1f}")
            sub_a, sub_h = f"ORtg {a['tm_ORTG_l15']:.1f} · DRtg {a['tm_DRTG_l15']:.1f}", f"ORtg {h['tm_ORTG_l15']:.1f} · DRtg {h['tm_DRTG_l15']:.1f}"
            out_a, out_h = a["players_out"], h["players_out"]
        else:
            g = teams_df[teams_df["game"] == gr["game"]].iloc[0]
            home_pts = (g["proj_total"] + g["proj_margin"]) / 2
            away_pts = (g["proj_total"] - g["proj_margin"]) / 2
            fav = home if g["spread_line"] > 0 else away
            mid = (f"{g['tipoff']}<br>Vegas: <b style='color:#e5e7eb'>{fav} -{abs(g['spread_line']):g}</b> · O/U {g['total_line']:g}"
                   f"<br>Model: {g['spread_pick']} ({g['spread_conf']:.0%}) · {g['total_pick']} ({g['total_conf']:.0%})")
            sub_a = f"Vegas implied {(g['total_line'] - g['spread_line']) / 2:.1f}"
            sub_h = f"Vegas implied {(g['total_line'] + g['spread_line']) / 2:.1f}"
            out_a, out_h = g.get("away_out", ""), g.get("home_out", "")

        st.markdown(f"""
        <div class='score'>
          <div class='tm'><div class='abbr'>{away}</div><div class='pts'>{away_pts:.0f}</div><div class='sub'>{sub_a}</div></div>
          <div class='mid'>@<br>{mid}<br><span style='font-size:.72rem'>model projection</span></div>
          <div class='tm'><div class='abbr'>{home}</div><div class='pts'>{home_pts:.0f}</div><div class='sub'>{sub_h}</div></div>
        </div>""", unsafe_allow_html=True)

        ci1, ci2 = st.columns(2)
        for col, tm, outs in ((ci1, away, out_a), (ci2, home, out_h)):
            with col:
                st.markdown(f"#### 🩹 {tm} injuries")
                if isinstance(outs, str) and outs:
                    st.markdown(f"<div class='note'>Regulars out (model adjusts teammates for this): <b>{html.escape(outs)}</b></div>",
                                unsafe_allow_html=True)
                st.markdown(_inj_html(inj, tm), unsafe_allow_html=True)

        # What each defense gives up by position: who to target
        st.markdown("#### 🛡️ Matchup spots: what each defense allows by position")
        dstat = "PTS" if gs == "NBA" else "fantasy_points_ppr"
        dm = defense_by_position(gs, dstat, 15 if gs == "NBA" else 6)
        if gs == "NFL":
            dm = dm[[c for c in ["QB", "RB", "WR", "TE"] if c in dm.columns]]
        rk = dm.rank(ascending=False, method="min")
        dc = st.columns(2)
        for col, tm, opp_tm in ((dc[0], away, home), (dc[1], home, away)):
            if tm in dm.index:
                tbl = pd.DataFrame({"Position": dm.columns, f"{dstat}/g allowed": dm.loc[tm].round(1).values,
                                    "Rank (1 = softest)": rk.loc[tm].astype(int).values})
                col.markdown(f"**{tm} defense** → good spots for **{opp_tm}** players at softly-ranked positions")
                col.dataframe(tbl, hide_index=True, width="stretch")

        st.markdown("#### 🎯 Props in this game: click a row")
        gp = props[(props["sport"] == gs) & (props["game"] == gr["game"])].sort_values("confidence", ascending=False)
        gc1, gc2 = st.columns([1, 3])
        gmin = gc1.slider("Min confidence", 0.5, 0.95, 0.55, 0.01, key="gc_conf")
        gstats = gc2.multiselect("Stats", sorted(gp["stat"].unique()), key="gc_stats", placeholder="All stats")
        gp = gp[gp["confidence"] >= gmin]
        if gstats:
            gp = gp[gp["stat"].isin(gstats)]
        gp = gp.reset_index(drop=True)
        ev2 = st.dataframe(
            gp[["PLAYER_NAME", "TEAM", "stat", "pick", "line", "proj", "edge", "confidence", "injury", "why"]],
            hide_index=True, width="stretch", height=380, on_select="rerun", selection_mode="single-row", key="gc_table",
            column_config={
                "PLAYER_NAME": "Player",
                "line": st.column_config.NumberColumn("Line", format="%.1f"),
                "proj": st.column_config.NumberColumn("Model", format="%.1f"),
                "edge": st.column_config.NumberColumn("Edge", format="%+.1f"),
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.5, max_value=1.0, format="percent"),
                "injury": "Status", "why": st.column_config.TextColumn("Why", width="large")})
        sel2 = ev2.selection.rows if ev2 and ev2.selection else []
        if sel2:
            st.divider()
            player_panel(gp.iloc[sel2[0]], "gc")

# ---------------------------------------------------------------------------- player deep dive
with tab_player:
    a, b, c, d = st.columns([1, 2.5, 1.5, 1])
    sp = a.selectbox("Sport", sorted(props["sport"].unique()), key="dd_sport")
    pp = props[props["sport"] == sp]
    name = b.selectbox("Player (playing in upcoming games)", sorted(pp["PLAYER_NAME"].unique()), key="dd_name")
    stat_opts = sorted(pp[pp["PLAYER_NAME"] == name]["stat"].unique())
    stat = c.selectbox("Stat", stat_opts, key="dd_stat")
    r = pp[(pp["PLAYER_NAME"] == name) & (pp["stat"] == stat)].iloc[0].copy()
    custom = d.number_input("Line", value=float(r["line"]), step=0.5, key="dd_line",
                            help="Type a sportsbook line to re-score it instantly")
    if custom != r["line"]:
        model = _bundle(sp)[stat]
        r["line"], r["line_src"] = custom, "custom"
        r["p_over"] = float(model.prob_over([r["proj"]], [custom])[0])
        r["pick"] = "OVER" if r["p_over"] >= 0.5 else "UNDER"
        r["confidence"] = max(r["p_over"], 1 - r["p_over"])
        r["edge"] = r["proj"] - custom
    player_panel(r, "dd")

    # All of this player's props on one strip
    st.markdown("#### Every prop for this player")
    allp = pp[pp["PLAYER_NAME"] == name][["stat", "line", "proj", "pick", "confidence", "edge"]]
    st.dataframe(allp, hide_index=True, width="stretch", column_config={
        "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.5, max_value=1.0, format="percent"),
        "proj": st.column_config.NumberColumn("Model", format="%.1f"),
        "edge": st.column_config.NumberColumn(format="%+.1f")})

# ---------------------------------------------------------------------------- games & teams
with tab_games:
    if "NBA" in sports:
        t = load_teams("NBA")
        if not t.empty:
            st.markdown("### NBA: projected scores")
            home = t[t["HOME"] == 1].copy()
            home["Game"] = home["OPP"] + " @ " + home["TEAM"]
            home["Projected score"] = (home["OPP"] + " " + home["opp_proj"].round(0).astype(int).astype(str) + " - "
                                       + home["TEAM"] + " " + home["proj_pts"].round(0).astype(int).astype(str))
            g1, g2 = st.columns([3, 2])
            with g1:
                st.dataframe(home[["Game", "Projected score", "proj_total", "proj_margin"]], hide_index=True,
                             width="stretch", column_config={
                                 "proj_total": st.column_config.NumberColumn("Proj total", format="%.1f"),
                                 "proj_margin": st.column_config.NumberColumn("Home margin", format="%+.1f")})
                st.caption("Compare with your sportsbook's spread and total. A gap of 4+ points is worth a closer look.")
            with g2:
                tt = t.sort_values("off_vs_def")
                fig = go.Figure(go.Bar(
                    x=tt["off_vs_def"], y=tt["TEAM"] + " vs " + tt["OPP"], orientation="h",
                    marker_color=[GREEN if x > 0 else RED for x in tt["off_vs_def"]],
                    hovertemplate="%{y}<br>Off rating − opp def rating: %{x:+.1f}<extra></extra>"))
                fig.update_layout(title="Offense vs defense mismatch (ORtg − opp DRtg, last 15)")
                st.plotly_chart(style_fig(fig, max(320, 22 * len(tt))), width="stretch")
    if "NFL" in sports:
        t = load_teams("NFL")
        if not t.empty:
            st.markdown(f"### NFL: spreads & totals vs Vegas")
            st.markdown("<div class='note'>In backtests against real closing lines this season the spread model is "
                        "about break-even and the totals model lost money. Use it as a tiebreaker, not a signal on its own.</div>",
                        unsafe_allow_html=True)
            t = t.copy()
            t["Game"] = t["away_team"] + " @ " + t["home_team"]
            n1, n2 = st.columns([3, 2])
            with n1:
                st.dataframe(t[["Game", "spread_line", "proj_margin", "spread_pick", "spread_conf",
                                "total_line", "proj_total", "total_pick", "total_conf"]], hide_index=True,
                             width="stretch", column_config={
                                 "spread_line": st.column_config.NumberColumn("Spread (home fav +)", format="%.1f"),
                                 "proj_margin": st.column_config.NumberColumn("Model margin", format="%+.1f"),
                                 "spread_pick": "ATS pick",
                                 "spread_conf": st.column_config.ProgressColumn("ATS conf", min_value=.5, max_value=1, format="percent"),
                                 "total_line": st.column_config.NumberColumn("Total", format="%.1f"),
                                 "proj_total": st.column_config.NumberColumn("Model total", format="%.1f"),
                                 "total_pick": "O/U pick",
                                 "total_conf": st.column_config.ProgressColumn("O/U conf", min_value=.5, max_value=1, format="percent")})
            with n2:
                fig = px.scatter(t, x="spread_line", y="proj_margin", text="Game")
                lim = [min(t["spread_line"].min(), t["proj_margin"].min()) - 2, max(t["spread_line"].max(), t["proj_margin"].max()) + 2]
                fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color=MUTED), showlegend=False))
                fig.update_traces(textposition="top center", marker=dict(size=10, color=BLUE), selector=dict(mode="markers+text"))
                fig.update_layout(title="Model margin vs Vegas spread (off the diagonal = disagreement)",
                                  xaxis_title="Vegas (home favored by)", yaxis_title="Model home margin")
                st.plotly_chart(style_fig(fig, 420), width="stretch")

# ---------------------------------------------------------------------------- defense vs position
with tab_def:
    a, b, c = st.columns([1, 2, 2])
    dsport = a.selectbox("Sport", sports, key="def_sport")
    if dsport == "NBA":
        dstat = b.selectbox("Stat allowed", ["PTS", "REB", "AST", "FG3M"], key="def_stat")
        win = c.slider("Last N games", 5, 30, 15, key="def_win")
    else:
        dstat = b.selectbox("Stat allowed", ["fantasy_points_ppr", "passing_yards", "rushing_yards", "receiving_yards",
                                             "receptions", "passing_tds"], key="def_stat_nfl")
        win = c.slider("Last N games", 3, 12, 6, key="def_win_nfl")
    m = defense_by_position(dsport, dstat, win)
    if dsport == "NFL":
        m = m[[c for c in ["QB", "RB", "WR", "TE"] if c in m.columns]]
    z = (m - m.mean()) / m.std()
    order = z.mean(axis=1).sort_values(ascending=False).index
    fig = go.Figure(go.Heatmap(
        z=z.loc[order].values, x=list(m.columns), y=list(order), text=m.loc[order].round(1).values,
        texttemplate="%{text}", colorscale=[[0, "#14532d"], [0.5, "#111827"], [1, "#7f1d1d"]], zmid=0,
        colorbar=dict(title="vs avg (σ)"),
        hovertemplate="%{y} vs %{x}: %{text} per game<extra></extra>"))
    fig.update_layout(title=f"{dstat} allowed per game by position. Red = soft defense (target it), green = tough")
    st.plotly_chart(style_fig(fig, max(500, 22 * len(order))), width="stretch")
    st.caption("Teams are sorted softest to toughest. Players facing red cells are the 'good matchup vs bad defense' spots.")

# ---------------------------------------------------------------------------- model performance
with tab_perf:
    st.markdown("### How the models did on this season (trained only on prior seasons)")
    for s in sports:
        acc = load_csv(f"{s.lower()}_accuracy.csv")
        bt = load_csv(f"{s.lower()}_backtest.csv")
        if acc.empty or bt.empty:
            st.info(f"No {s} backtest yet. Click 🧠 Train.")
            continue
        st.markdown(f"#### {s}")
        acc["improvement"] = 100 * (1 - acc["mae_model"] / acc["mae_baseline"])
        p1, p2 = st.columns([2, 3])
        with p1:
            fig = go.Figure(go.Bar(x=acc["improvement"], y=acc["stat"], orientation="h",
                                   marker_color=[GREEN if x > 0 else RED for x in acc["improvement"]],
                                   text=acc["improvement"].map("{:+.1f}%".format), textposition="outside",
                                   customdata=acc[["mae_model", "mae_baseline"]],
                                   hovertemplate="%{y}: model MAE %{customdata[0]:.2f} vs baseline %{customdata[1]:.2f}<extra></extra>"))
            fig.update_layout(title="Error reduction vs recent average (NFL spread/total: vs Vegas)")
            st.plotly_chart(style_fig(fig, 60 + 34 * len(acc)), width="stretch")
        with p2:
            bt = bt.copy()
            bt["bets"] = pd.to_numeric(bt["bets"])
            # middle confidence tier for each stat
            pick = bt[bt["strategy"].str.startswith("model")].groupby("stat", sort=False).nth(1).reset_index(drop=True)
            under = bt[bt["strategy"] == "always UNDER"].set_index("stat")["hit_rate"]
            over = bt[bt["strategy"] == "always OVER"].set_index("stat")["hit_rate"]
            naive = pd.concat([under, over], axis=1).max(axis=1)
            fig = go.Figure()
            fig.add_bar(x=pick["stat"], y=pick["hit_rate"], name="Model (middle confidence tier)",
                        marker_color=BLUE, customdata=pick["bets"],
                        hovertemplate="%{x}: %{y:.1%} on %{customdata} bets<extra></extra>")
            fig.add_bar(x=pick["stat"], y=naive.reindex(pick["stat"]).values, name="Best naive side (always over/under)",
                        marker_color="#475569")
            fig.add_hline(y=BREAKEVEN, line_dash="dash", line_color=AMBER, annotation_text="break-even at -110 (52.4%)")
            fig.update_layout(title="Hit rate: model vs just betting one side", yaxis_tickformat=".0%", barmode="group",
                              yaxis_range=[0.3, 0.85])
            st.plotly_chart(style_fig(fig, 380), width="stretch")
        with st.expander(f"Full {s} backtest table"):
            st.dataframe(bt, hide_index=True, width="stretch", column_config={
                "hit_rate": st.column_config.NumberColumn(format="%.3f"),
                "roi_at_-110": st.column_config.NumberColumn("ROI @ -110", format="%+.3f")})
    st.markdown("<div class='note'>Player-prop backtests use proxy lines, because free data has no historical prop lines. "
                "The fair comparison is the blue bar vs the grey bar. Only the NFL spread/total rows use <b>real</b> Vegas lines.</div>",
                unsafe_allow_html=True)

# ---------------------------------------------------------------------------- my lines
with tab_lines:
    st.markdown("### Enter real sportsbook lines")
    st.caption("Type the props you see at your book, then click **Score my lines**. Matched picks get a BOOK badge "
               "everywhere in the app" + (" (lines are kept for this browser session)." if VIEW_ONLY else "."))
    names = sorted(props["PLAYER_NAME"].unique())
    edited = st.data_editor(
        st.session_state.lines_df, num_rows="dynamic", width="stretch", key="lines_editor",
        column_config={
            "sport": st.column_config.SelectboxColumn("Sport", options=["nba", "nfl"], required=True),
            "player": st.column_config.SelectboxColumn("Player", options=names, required=True),
            "stat": st.column_config.SelectboxColumn("Stat", options=STATS["NBA"] + STATS["NFL"], required=True),
            "line": st.column_config.NumberColumn("Line", step=0.5, required=True),
        })
    l1, l2, _ = st.columns([1, 1, 3])
    if l1.button("🎯 Score my lines", type="primary", width="stretch"):
        edited = edited.dropna()
        if not VIEW_ONLY:
            edited.to_csv(LINES_FILE, index=False)
        st.session_state.lines_df = edited
        st.rerun()
    if l2.button("Clear", width="stretch"):
        st.session_state.lines_df = pd.DataFrame(columns=["sport", "player", "stat", "line"])
        LINES_FILE.unlink(missing_ok=True)
        st.rerun()

    booked = props[props["line_src"] == "book"].sort_values("confidence", ascending=False)
    if not booked.empty:
        st.markdown("#### Your lines, scored")
        st.dataframe(booked[["sport", "PLAYER_NAME", "stat", "line", "proj", "pick", "confidence", "edge", "why"]],
                     hide_index=True, width="stretch", column_config={
                         "proj": st.column_config.NumberColumn("Model", format="%.1f"),
                         "edge": st.column_config.NumberColumn(format="%+.1f"),
                         "confidence": st.column_config.ProgressColumn("Confidence", min_value=.5, max_value=1, format="percent")})
