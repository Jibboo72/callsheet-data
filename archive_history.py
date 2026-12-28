"""
Keep what the live pipeline throws away.

Two files are overwritten or pruned on purpose by the live jobs:
  data/odds-2026.json, data/cfb-odds-2026.json   replaced by every odds pull
  data/closing-2026.json                         games pruned after 21 days

This script copies them into data/history/ so line movement, opening vs
closing prices and prop closing-line value can be studied later.

    python3 archive_history.py            # archive everything new

It only ever ADDS files. Nothing here reads or changes any other data file,
and a second run with nothing new does nothing.

Layout (all gzip-compressed JSON, small and append-only so git history
stays light):
  data/history/odds/<file>_<pulled UTC>.json.gz     one per odds pull
  data/history/closing/<league>/<game id>.json.gz   one per game, once
"""
import glob
import gzip
import json
import os
import re
import sys
from datetime import datetime, timezone

HIST = os.path.join("data", "history")


def stamp(ts):
    """'2026-12-27T16:24:32+00:00' -> '20261227T162432Z' (always UTC)."""
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    except Exception:
        return None


def write_gz(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()
    with open(path, "wb") as f:
        # mtime=0 so the same content always gives the same bytes
        f.write(gzip.compress(raw, 9, mtime=0))


def archive_odds_snapshots():
    added = 0
    for src in sorted(glob.glob("data/odds-*.json") + glob.glob("data/cfb-odds-*.json")):
        name = os.path.basename(src)[:-5]  # odds-2026 / cfb-odds-2026
        try:
            d = json.load(open(src))
        except Exception as e:
            print(f"skip {src}: {e}")
            continue
        st = stamp(d.get("pulled"))
        if not st:
            print(f"skip {src}: no usable 'pulled' time")
            continue
        out = os.path.join(HIST, "odds", f"{name}_{st}.json.gz")
        if os.path.exists(out):
            continue
        write_gz(out, d)
        added += 1
        print(f"saved {out}")
    return added


def archive_closing():
    added = 0
    for src in sorted(glob.glob("data/closing-*.json")):
        season = re.search(r"closing-(\d+)", src)
        season = season.group(1) if season else "unknown"
        try:
            d = json.load(open(src))
        except Exception as e:
            print(f"skip {src}: {e}")
            continue
        for gid, g in (d.get("games") or {}).items():
            league = str(g.get("league") or "unknown").lower()
            out = os.path.join(HIST, "closing", f"{league}-{season}", f"{gid}.json.gz")
            rec = dict(g, id=gid)
            if os.path.exists(out):
                try:
                    old = json.loads(gzip.open(out).read())
                    # keep the first capture unless a later one replaces it
                    if str(old.get("captured")) >= str(g.get("captured")):
                        continue
                except Exception:
                    pass
            write_gz(out, rec)
            added += 1
            print(f"saved {out}")
    return added


if __name__ == "__main__":
    n = archive_odds_snapshots() + archive_closing()
    print(f"{n} new file(s)")
    sys.exit(0)
