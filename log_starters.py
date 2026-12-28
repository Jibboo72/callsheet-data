"""
Write down who is expected to start at quarterback, with a timestamp.

The odds pull keeps the lines, but not what we believed about the quarterbacks
when each line was posted. This script records that at every NFL odds pull, so
the line moves can later be scored against what we knew and when.

    python3 log_starters.py

Writes ONE new file per run (never edits an old one):
  data/history/starters/starters_<UTC stamp>.json.gz
holding, for the next two unplayed weeks:
  games         game id, kickoff, teams, and the starters nflverse lists
  last_starters each team's quarterback in its most recent played game
  espn_qb       every quarterback on ESPN's injury feed (any status), with
                data/overrides.json applied, as the live model sees it
Raw inputs only -- the starter rules can be re-run on them later and changed
without losing the record. Needs no API key and spends no credits. Any failure
exits quietly with no file (the workflow also marks the step non-blocking).
"""
import gzip
import json
import os
import sys
from datetime import datetime, timezone

OUT = os.path.join("data", "history", "starters")


def main():
    from power_ratings import load_games
    g = load_games()
    g = g[(g.game_type == "REG")]
    cur = g.season.max()
    g = g[g.season == cur]
    up = g[g.home_score.isna()]
    if up.empty:
        print("No unplayed games: nothing to log.")
        return
    weeks = sorted(up.week.unique())[:2]

    def nm(v):
        return v if isinstance(v, str) and v else None

    games = [dict(game_id=r.game_id, week=int(r.week), gameday=str(r.gameday), gametime=str(r.gametime),
                  home=r.home_team, away=r.away_team,
                  home_qb=nm(r.home_qb_name), away_qb=nm(r.away_qb_name))
             for r in up[up.week.isin(weeks)].itertuples()]

    last = {}
    played = g.dropna(subset=["home_score"]).sort_values("week")
    for r in played.itertuples():
        if nm(r.home_qb_name):
            last[r.home_team] = nm(r.home_qb_name)
        if nm(r.away_qb_name):
            last[r.away_team] = nm(r.away_qb_name)

    espn = []
    try:
        from export_games import _espn_injury_rows_raw
        from overrides import apply_to_injury_rows
        rows = apply_to_injury_rows(_espn_injury_rows_raw())
        espn = [dict(team=r["team"], name=r["name"], status=r["status"])
                for r in rows if str(r.get("position", "")).upper() == "QB"]
    except Exception as e:
        print(f"warning: ESPN feed unavailable ({e})", file=sys.stderr)

    now = datetime.now(timezone.utc)
    rec = dict(logged_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"), season=int(cur), weeks=[int(w) for w in weeks],
               games=games, last_starters=last, espn_qb=espn)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "starters_%s.json.gz" % now.strftime("%Y%m%dT%H%M%SZ"))
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(rec, f, separators=(",", ":"))
    print(f"wrote {path}: {len(games)} games, {len(last)} teams, {len(espn)} ESPN quarterback rows")


if __name__ == "__main__":
    main()
