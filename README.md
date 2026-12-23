# Sports-Betting-Python

Finds NBA and NFL betting outliers. It trains gradient-boosted models on past seasons, tests them on the current season, then scores upcoming games for player props and team matchups.

## Setup

The virtualenv (`~/.venvs/sportsbet`) and every generated file (data, models, reports, at `~/.sportsbet/`) live **outside** this folder. Documents syncs to iCloud, and iCloud locks or evicts files there, which made Python hang and corrupted a data file. Set `SPORTSBET_HOME` to put the data somewhere else.

```bash
python3 -m venv ~/.venvs/sportsbet
~/.venvs/sportsbet/bin/pip install -r requirements.txt   # includes streamlit + plotly
alias sb="~/.venvs/sportsbet/bin/python ~/Documents/python/sportsbet.py"   # optional
```

## Dashboard (easiest)

```bash
~/.venvs/sportsbet/bin/streamlit run ~/Documents/python/app.py
```

Use the sidebar buttons to download data, train and generate picks. **🏟️ Game center** lets you click any game to see the projected score, both teams' injury reports, which positions each defense is soft against, and every prop in that game. Click any pick to see its chart, the model's outcome range, history vs the opponent and (NBA) defender matchups, then add it to your bet slip. Other tabs cover projected game scores and spreads, a defense-vs-position heatmap, model backtests, and an editor where you type real sportsbook lines to score.

## Online dashboard (Streamlit Community Cloud)

The hosted app is **view-only**. stats.nba.com blocks cloud servers, so your Mac does the scraping and training, and the cloud app reads the results.

- **Every day at 12:00** a launchd job (`~/Library/LaunchAgents/com.edgefinder.daily.plist`) runs `~/.sportsbet/run_daily.sh`. That script pulls `main` into `~/.sportsbet/code`, runs `sportsbet.py daily` (fetch → train → predict → publish), and shows a macOS notification when it's done. If the Mac is asleep at noon, the job runs when it wakes. It can't run while the Mac is shut down.
- `publish` force-pushes a ~7 MB bundle to the **`data`** branch. That branch is replaced every time, so history doesn't grow.
- The cloud app downloads the bundle from `raw.githubusercontent.com/.../data` and checks for a new one every 10 minutes.

Useful commands:
```bash
launchctl kickstart gui/$(id -u)/com.edgefinder.daily     # run the daily job now
tail -5 ~/.sportsbet/daily_history.log                    # did recent runs succeed?
~/.venvs/sportsbet/bin/python sportsbet.py publish        # push current picks without re-running
launchctl bootout gui/$(id -u)/com.edgefinder.daily       # turn the schedule off
```

If you make the repo **private**, add a GitHub token with read access to the app's secrets on Streamlit Cloud as `GITHUB_TOKEN = "..."`.

## Command line

```bash
sb fetch                 # refresh data (only the current season is re-downloaded)
sb train                 # retrain + write reports/nba_backtest.md, reports/nfl_backtest.md
sb predict --top 25      # today's/tomorrow's NBA games + this week's NFL games
sb run                   # all three
sb predict --sport nba --lines my_lines.csv     # score REAL sportsbook lines
sb matchup --player "Curry" --vs LAC            # NBA scorer vs each defender on a team
```

Full results go to `~/.sportsbet/reports/`.

## Data sources (free, no API keys)

| Sport | Source | What |
|---|---|---|
| NBA | stats.nba.com via `nba_api` | Player and team game logs 2017-18 to now, positions, **player-vs-defender matchup tracking** |
| NFL | nflverse via `nflreadpy` | Weekly player stats 2012 to now, schedules with **closing spreads and totals**, injury reports |

## Features

- **Player form:** rolling 5/10/30-game (NBA) or 3/8-game (NFL) averages, an exponentially weighted average, volatility, minutes and usage, target and carry share
- **Matchup vs team:** what the opposing defense allows to the player's position (G/F/C, or QB/RB/WR/TE), the opponent's defensive rating and pace
- **Player vs team history:** how the player has done against this opponent compared with his normal output
- **Player vs player (NBA):** points per 100 tracked possessions against the defenders on tonight's opponent, from prior seasons, compared with his overall rate
- **Injuries:** live ESPN injury reports for both sports, plus nflverse for NFL. Players listed Out, Doubtful or on IR are removed, and so is anyone who missed his team's last 3 NBA games or last 2 NFL games. Questionable players stay but are flagged ⚠️.
- **Missing teammates:** for every game, history included, the model knows how many minutes, points and shots (NBA) or how much target share, carries and passing (NFL) each team is missing from regulars who sat out. That's how it learns that a star sitting means more usage for everyone else.
- **Game context:** home/away, rest days, Vegas implied team total (NFL), dome and wind
- **Team model:** team offense vs opponent defense (`off_vs_def` > 0 means a good offense meets a bad defense)

There's no leakage: every feature for a game is built only from games played before that date.

## How to read the backtest

The free data has no historical **player-prop** lines, so the props backtest uses a proxy line: the player's recent average rounded to .5. Each table compares the model with *always OVER* and *always UNDER*. Unders hit often against that proxy because scoring is right-skewed, so judge the model by how far it beats *always UNDER*.

Real sportsbook lines are sharper than the proxy. The NFL spread/total model, tested against **real** closing lines, finishes about break-even. Treat the output as a research shortlist, not guaranteed winners. To test against real lines, save the lines you see into a CSV like `lines_template.csv` and pass `--lines`.

Stat names: NBA `PTS REB AST FG3M PRA`; NFL `passing_yards passing_tds completions attempts rushing_yards carries receptions receiving_yards`.

## Limitations

- Injury reports change right up to tip-off. Click 🎯 Picks again close to game time to rescore with the latest report.
- The props model doesn't know about trades or lineup changes until they appear in the game logs.
