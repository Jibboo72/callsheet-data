"""Open bets for the SportsMF phone widget.

The widget can't read sync.json (over a megabyte), so this writes a small
data/watch.json: each bet still pending, with the teams whose games decide it.
The widget then asks ESPN for those teams' current games.

    python export_watch.py data/sync.json data/watch.json

Team lookup, in order: the bet's own game id (NFL "2026_15_SF_LAC", or an
ESPN college event id), each parlay leg's game, then player names (full name,
or "R.SHAHEED" style from the slip) against roster-2026.json.
"""
import json, re, sys, time, urllib.request

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/sync.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/watch.json"
ROSTER = "data/roster-2026.json"
DAYS = 8  # bets placed in the last 8 days
NFL_FIX = {"LA": "LAR", "WAS": "WSH"}  # nflverse -> ESPN


def load(p, d):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return d


def norm(s):
    return re.sub(r"[^a-z ]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", str(s or "").lower())).strip()


roster = (load(ROSTER, {}) or {}).get("players", {})
full, initial = {}, {}
for p in roster.values():
    nm, tm = norm(p.get("name")), p.get("team")
    if not nm or not tm:
        continue
    full[nm] = tm
    parts = nm.split()
    if len(parts) >= 2:
        initial.setdefault(parts[0][0] + "." + parts[-1], set()).add(tm)


def nfl(t):
    return {"lg": "nfl", "t": NFL_FIX.get(t, t)}


def from_game(g):
    g = str(g or "")
    m = re.match(r"^\d{4}_\d{2}_([A-Z]{2,3})_([A-Z]{2,3})$", g)
    if m:
        return [nfl(m.group(1)), nfl(m.group(2))]
    if re.match(r"^\d{6,}$", g):
        return cfb_teams(g)
    return []


_cfb = {}


def cfb_teams(eid):
    """ESPN college event id -> the two ESPN team ids (one small call per game)."""
    if eid in _cfb:
        return _cfb[eid]
    out = []
    try:
        u = f"https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary?event={eid}"
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
            s = json.load(r)
        for c in s["header"]["competitions"][0]["competitors"]:
            out.append({"lg": "cfb", "t": str(c["team"]["id"])})
    except Exception as e:
        print("cfb lookup failed", eid, e)
    _cfb[eid] = out
    return out


def from_names(*texts):
    found = []
    blob = " " + " ".join(norm(t) for t in texts if t) + " "
    for nm, tm in full.items():
        if len(nm) > 5 and f" {nm} " in blob:
            found.append(nfl(tm))
    return found


def from_slip(slip):
    """'fanduel|1.76|8605|R.SHAHEED ATD/T.HORTON ATD' -> teams of each leg."""
    found, parts = [], str(slip or "").split("|")
    if len(parts) < 4:
        return found
    for leg in parts[3].split("/"):
        m = re.match(r"^\s*([A-Za-z])\.\s*([A-Za-z'\-]+)", leg)
        if m:
            ts = initial.get(m.group(1).lower() + "." + norm(m.group(2)), set())
            if len(ts) == 1:
                found.append(nfl(next(iter(ts))))
    return found


def slip_label(slip):
    parts = str(slip or "").split("|")
    if len(parts) < 4 or "/" not in parts[3] and not re.search(r"[A-Z]\.[A-Z]", parts[3]):
        return None
    legs = [re.sub(r"^[A-Za-z]\.\s*", "", l).strip().title().replace(" Atd", " TD") for l in parts[3].split("/")]
    return " + ".join(legs)


def teams_for(b):
    ts = from_game(b.get("game"))
    for l in b.get("legs") or []:
        ts += from_game(l.get("game")) or from_names(l.get("pickWho"), l.get("match"))
    if not ts:
        ts = from_names(b.get("pickWho"), b.get("match"), b.get("desc")) or from_slip(b.get("slipKey"))
    seen, out = set(), []
    for t in ts:
        k = t["lg"] + ":" + t["t"]
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out[:4]


def label(b):
    d = str(b.get("desc") or "").strip()
    if re.search(r"\d+ bets?, pending", d) or not d:
        d = slip_label(b.get("slipKey")) or d or "Bet"
    d = re.sub(r"\b(\w+(?: \w+)?) \1\b", r"\1", d)  # "Keenan Allen Keenan Allen"
    d = re.sub(r" 1\+ anytime td$", " TD", d, flags=re.I)
    return d[:60]


def main():
    s = load(SRC, {})
    bets = ((s.get("bank") or {}).get("bets")) or []
    cut = (time.time() - DAYS * 86400) * 1000
    out = []
    for b in bets:
        if b.get("paper") or b.get("result") not in (None, "") or (b.get("ts") or 0) < cut:
            continue
        odds = b.get("odds") if b.get("odds") is not None else b.get("ticketOdds")
        out.append({
            "id": b.get("id"),
            "label": label(b),
            "odds": odds,
            "stake": b.get("stake"),
            "book": b.get("book"),
            "teams": teams_for(b),
            "gdate": b.get("gdate"),
        })
    out.sort(key=lambda x: x["id"] or "")
    doc = {"kind": "watch", "bets": out}
    old = load(OUT, None)
    if old and old.get("bets") == out:
        print("No change.")
        return
    doc["updated"] = int(time.time())
    with open(OUT, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"{len(out)} open bets -> {OUT}")


if __name__ == "__main__":
    main()
