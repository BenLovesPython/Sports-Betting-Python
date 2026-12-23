"""Sports betting outlier finder (NBA + NFL).

    python sportsbet.py fetch    [--sport nba|nfl|all] [--force]
    python sportsbet.py train    [--sport ...]
    python sportsbet.py predict  [--sport ...] [--lines lines.csv] [--top 25] [--days 1]
    python sportsbet.py run      [--sport ...]          # fetch + train + predict
    python sportsbet.py matchup  --player "Tatum" --vs NYK   # NBA player-vs-defenders breakdown
"""
import argparse

from sportsbet import nba, nfl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fetch", "train", "predict", "run", "matchup"])
    ap.add_argument("--sport", default="all", choices=["nba", "nfl", "all"])
    ap.add_argument("--force", action="store_true", help="re-download past seasons too")
    ap.add_argument("--lines", help="CSV of real sportsbook lines: sport,player,stat,line")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--days", type=int, default=1, help="NBA: look this many days ahead")
    ap.add_argument("--player")
    ap.add_argument("--vs")
    a = ap.parse_args()
    
    if a.command == "matchup":
        if not (a.player and a.vs):
            ap.error("matchup needs --player and --vs")
        nba.matchup(a.player, a.vs)
        return

    sports = {"nba": [nba], "nfl": [nfl], "all": [nba, nfl]}[a.sport]
    for mod in sports:
        name = mod.__name__.split(".")[-1].upper()
        if a.command in ("fetch", "run"):
            print(f"\n[{name}] fetching data")
            mod.fetch(force=a.force)
        if a.command in ("train", "run"):
            print(f"\n[{name}] training")
            mod.train()
        if a.command in ("predict", "run"):
            print(f"\n[{name}] predicting")
            if mod is nba:
                mod.predict(lines=a.lines, top=a.top, days=a.days)
            else:
                mod.predict(lines=a.lines, top=a.top)


if __name__ == "__main__":
    main()
