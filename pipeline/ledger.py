"""Records the bets this model claims, then settles them against what actually happened.

Every build writes down the bets for games that have not started, and looks up results for the
ones that have. Nothing here changes the model: it is a scoreboard, kept so the model's claims
can be checked against reality over time rather than taken on trust.
"""
import json, os
import numpy as np
import pandas as pd

from common import pid

BANDS = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.70), (0.70, 1.01)]
NEEDED = 400          # roughly what it takes to tell a 55% bet from a coin flip


def load(path):
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, list) else d.get("bets", [])
    except Exception:
        return []


def bet_id(sport, game_id, b):
    return "|".join([sport, str(game_id), pid(b["player_id"]), b["stat"], str(b["line"]), b["side"]])


def record(ledger, sport, games, now, per_game=3):
    """Add the top bets for games that have not started yet. One entry per bet, never rewritten."""
    have = {r["id"] for r in ledger}
    added = 0
    for g in games:
        tip = pd.Timestamp(g["time"])
        if tip <= now:
            continue
        for b in (g.get("bets") or [])[:per_game]:
            rid = bet_id(sport, g["id"], b)
            if rid in have:
                continue
            ledger.append(dict(id=rid, sport=sport, game_id=str(g["id"]), game=g["away"] + " @ " + g["home"],
                               time=g["time"], date=str(tip.tz_convert("America/New_York").date()),
                               week=g.get("week"), season=g.get("season"),
                               player_id=pid(b["player_id"]), player=b["player"], team=b["team"], opp=b["opp"],
                               stat=b["stat"], label=b["label"], line=b["line"], side=b["side"], books=b.get("books"), ref=b.get("ref"),
                               chance=round(b["chance"], 4), edge=round(b["edge"], 4), proj=round(b["proj"], 2),
                               status="open", actual=None, logged=now.strftime("%Y-%m-%dT%H:%M:%SZ")))
            added += 1
    return added


def settle_nba(ledger, df):
    """Look up what each open NBA bet's player actually did."""
    done = 0
    cols = {"points": "points", "rebounds": "rebounds", "assists": "assists",
            "threes": "three_point_field_goals_made", "pra": "pra"}
    if df is None or df.empty:
        return 0
    d = df.copy()
    d["day"] = d.date.dt.date.astype(str)
    idx = {}
    for r in d.itertuples():
        idx[(pid(r.player_id), r.day)] = r
    played = set(d.groupby(["game_id"]).groups.keys())
    team_days = set(zip(d.team.astype(str), d.day))
    for rec in ledger:
        if rec["status"] != "open" or rec["sport"] != "nba":
            continue
        row = idx.get((pid(rec["player_id"]), rec["date"]))
        if row is None:
            # the game has to have been played before a no-show counts as a scratch
            if (str(rec["team"]), rec["date"]) in team_days:
                rec["status"], rec["actual"] = "void", None
                done += 1
            continue
        val = float(getattr(row, cols[rec["stat"]]))
        rec["actual"] = val
        rec["status"] = "hit" if ((val > rec["line"]) == (rec["side"] == "over")) else "miss"
        done += 1
    return done


def settle_nfl(ledger, df):
    done = 0
    cols = {"pass_yds": "passing_yards", "rush_yds": "rushing_yards",
            "rec_yds": "receiving_yards", "receptions": "receptions"}
    if df is None or df.empty:
        return 0
    idx = {}
    for r in df.itertuples():
        idx[(pid(r.player_id), int(r.season), int(r.week))] = r
    team_weeks = set(zip(df.team.astype(str), df.season.astype(int), df.week.astype(int)))
    for rec in ledger:
        if rec["status"] != "open" or rec["sport"] != "nfl" or rec.get("week") is None:
            continue
        season = int(rec.get("season") or pd.Timestamp(rec["time"]).year)
        key = (pid(rec["player_id"]), season, int(rec["week"]))
        row = idx.get(key)
        if row is None:
            if (str(rec["team"]), season, int(rec["week"])) in team_weeks:
                rec["status"], rec["actual"] = "void", None
                done += 1
            continue
        val = float(getattr(row, cols[rec["stat"]]))
        rec["actual"] = val
        rec["status"] = "hit" if ((val > rec["line"]) == (rec["side"] == "over")) else "miss"
        done += 1
    return done


def summary(ledger):
    """An honest scoreboard: what was predicted, what happened, and whether it is enough to mean anything."""
    done = [r for r in ledger if r["status"] in ("hit", "miss")]
    out = dict(logged=len(ledger), open=sum(1 for r in ledger if r["status"] == "open"),
               void=sum(1 for r in ledger if r["status"] == "void"), settled=len(done), needed=NEEDED)
    if not done:
        out["bands"], out["by_sport"], out["recent"] = [], [], []
        return out
    p = np.array([r["chance"] for r in done])
    hit = np.array([1.0 if r["status"] == "hit" else 0.0 for r in done])
    out["predicted"] = round(float(p.mean()), 4)
    out["actual"] = round(float(hit.mean()), 4)
    # a rough 95% interval on the hit rate, so a short record is not read as a verdict
    se = float(np.sqrt(max(hit.mean() * (1 - hit.mean()), 0.01) / len(hit)))
    out["actual_low"] = round(max(0.0, hit.mean() - 1.96 * se), 4)
    out["actual_high"] = round(min(1.0, hit.mean() + 1.96 * se), 4)
    out["bands"] = [dict(lo=lo, hi=hi, n=int(((p >= lo) & (p < hi)).sum()),
                         predicted=round(float(p[(p >= lo) & (p < hi)].mean()), 4) if ((p >= lo) & (p < hi)).any() else None,
                         actual=round(float(hit[(p >= lo) & (p < hi)].mean()), 4) if ((p >= lo) & (p < hi)).any() else None)
                    for lo, hi in BANDS]
    out["by_sport"] = []
    for sp in ("nfl", "nba"):
        m = np.array([r["sport"] == sp for r in done])
        if m.any():
            out["by_sport"].append(dict(sport=sp, n=int(m.sum()), predicted=round(float(p[m].mean()), 4), actual=round(float(hit[m].mean()), 4)))
    out["recent"] = [dict(date=r["date"], sport=r["sport"], player=r["player"], label=r["label"], line=r["line"],
                          side=r["side"], chance=r["chance"], actual=r["actual"], status=r["status"])
                     for r in sorted(done, key=lambda r: r["time"], reverse=True)[:12]]
    return out


def migrate(ledger):
    """Bring entries written before player ids were normalised onto the current keys, so a bet
    already on the books is not written down a second time under its tidied id."""
    for r in ledger:
        clean = pid(r.get("player_id"))
        if clean != r.get("player_id"):
            r["player_id"] = clean
        parts = str(r.get("id", "")).split("|")
        if len(parts) == 6:
            parts[2] = pid(parts[2])
            r["id"] = "|".join(parts)
    seen, out = set(), []
    for r in ledger:
        if r["id"] in seen:
            continue
        seen.add(r["id"]); out.append(r)
    return out


def update(path, sport_games, frames, now, keep_days=120):
    """Settle what finished, write down what is coming, and return the scoreboard."""
    ledger = migrate(load(path))
    settled = settle_nba(ledger, frames.get("nba")) + settle_nfl(ledger, frames.get("nfl"))
    added = 0
    for sport, games in sport_games.items():
        added += record(ledger, sport, games, now)
    cutoff = (now - pd.Timedelta(days=keep_days)).strftime("%Y-%m-%d")
    ledger = [r for r in ledger if r["date"] >= cutoff]
    ledger.sort(key=lambda r: (r["time"], r["id"]))
    return ledger, summary(ledger), dict(added=added, settled=settled)
