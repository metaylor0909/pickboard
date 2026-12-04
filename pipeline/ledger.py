"""Records the bets this model claims, then settles them against what actually happened.

Every build writes down the bets for games that have not started, and looks up results for the
ones that have. Nothing here changes the model: it is a scoreboard, kept so the model's claims
can be checked against reality over time rather than taken on trust.
"""
import json, os
import numpy as np
import pandas as pd

from common import norm_name, pid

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
    """One id per position: this player, this stat, this game.

    The line used to be part of it, which meant a line moving between runs minted a new id and the
    same position was written down again -- three Travis Kelce receiving-yards entries at 41.5,
    47.5 and 48.5 for one game. That is one bet, not three, and counting it three times inflates
    the record while overweighting exactly the games whose lines moved, which is a biased slice
    rather than a random one. The side is left out too: the same player's same stat is one
    position whichever way the model leans on it.
    """
    return "|".join([sport, str(game_id), pid(b["player_id"]), b["stat"]])


def record(ledger, sport, games, now, per_game=3):
    """Add the top bets for games that have not started yet.

    One entry per position, never rewritten. The first line at which the model claimed the edge is
    the one kept: it is the claim made with the most lead time, it cannot be quietly revised as
    news lands, and it stops the record being flattered by a line drifting toward the truth.
    """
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
        out["bands"], out["by_sport"], out["recent"], out["by_day"] = [], [], [], []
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
    # a night at a time, because "how did last night go" is the question actually being asked
    by_day = {}
    for r in done:
        d = by_day.setdefault(r["date"], {"date": r["date"], "n": 0, "hit": 0, "predicted": 0.0})
        d["n"] += 1
        d["hit"] += 1 if r["status"] == "hit" else 0
        d["predicted"] += r["chance"]
    out["by_day"] = [dict(date=d["date"], n=d["n"], hit=d["hit"],
                          predicted=round(d["predicted"] / d["n"], 4), actual=round(d["hit"] / d["n"], 4))
                     for d in sorted(by_day.values(), key=lambda x: x["date"], reverse=True)[:14]]
    out["recent"] = [dict(date=r["date"], sport=r["sport"], player=r["player"], label=r["label"], line=r["line"],
                          side=r["side"], chance=r["chance"], actual=r["actual"], status=r["status"])
                     for r in sorted(done, key=lambda r: r["time"], reverse=True)[:40]]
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
    # rewrite ids onto the position-based scheme, then keep the earliest entry for each position.
    # Earliest, not best: it was chosen before the result was known, so the collapse cannot pick
    # the flattering one.
    for r in ledger:
        parts = str(r.get("id", "")).split("|")
        if len(parts) > 4:
            r["id"] = "|".join(parts[:4])
    best = {}
    for r in sorted(ledger, key=lambda x: (x.get("logged") or "", x.get("line") or 0)):
        best.setdefault(r["id"], r)
    return [r for r in ledger if best.get(r["id"]) is r]


def update(path, sport_games, frames, now, keep_days=120):
    """Settle what finished, write down what is coming, and return the scoreboard."""
    ledger = migrate(load(path))
    # ESPN first for the night just played, then the stats feed as the backstop for anything older
    settled = settle_nba_espn(ledger, now) + settle_nfl_espn(ledger, now)
    settled += settle_nba(ledger, frames.get("nba")) + settle_nfl(ledger, frames.get("nfl"))
    added = 0
    for sport, games in sport_games.items():
        added += record(ledger, sport, games, now)
    cutoff = (now - pd.Timedelta(days=keep_days)).strftime("%Y-%m-%d")
    ledger = [r for r in ledger if r["date"] >= cutoff]
    ledger.sort(key=lambda r: (r["time"], r["id"]))
    return ledger, summary(ledger), dict(added=added, settled=settled)


# ---------------------------------------------------------------------------
# Same-night settlement
#
# The season stats feed publishes a day or two behind, so a bet placed on Tuesday could not be
# graded until Thursday and the record was permanently blank for the night just played. ESPN posts
# a box score within minutes of the final buzzer, so open bets are graded from there first and the
# stats feed stays the backstop. NBA only for now: its ids in this ledger are ESPN's own, so a
# player matches exactly. The NFL ledger carries nflverse ids, which would need name matching, and
# a wrong grade is worse than a late one.
# ---------------------------------------------------------------------------

ESPN_NBA = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"


def _espn(url, timeout=25):
    import urllib.request
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "pickboard/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _made(v):
    """ESPN writes a made-attempted stat as "7-12"; the made half is the one that settles a bet."""
    try:
        return float(str(v).split("-")[0])
    except Exception:
        return None


def espn_nba_day(day):
    """{espn athlete id: stats} plus the set of team abbreviations that actually played that day."""
    ymd = str(day).replace("-", "")
    board = _espn(f"{ESPN_NBA}/scoreboard?dates={ymd}&limit=100")
    out, teams = {}, set()
    for ev in (board.get("events") or []):
        comp = (ev.get("competitions") or [{}])[0]
        # only a finished game can settle anything
        if not ((comp.get("status") or {}).get("type") or {}).get("completed"):
            continue
        for c in (comp.get("competitors") or []):
            ab = ((c.get("team") or {}).get("abbreviation") or "").upper()
            if ab:
                teams.add(ab)
        try:
            summary = _espn(f"{ESPN_NBA}/summary?event={ev.get('id')}")
        except Exception:
            continue
        for side in ((summary.get("boxscore") or {}).get("players") or []):
            for grp in (side.get("statistics") or []):
                names = [str(n).upper() for n in (grp.get("names") or [])]
                for a in (grp.get("athletes") or []):
                    aid = str(((a.get("athlete") or {}).get("id") or "")).strip()
                    vals = a.get("stats") or []
                    if not aid or a.get("didNotPlay") or len(vals) != len(names):
                        continue
                    s = dict(zip(names, vals))
                    try:
                        pts, reb, ast = float(s["PTS"]), float(s["REB"]), float(s["AST"])
                    except Exception:
                        continue
                    out[aid] = {"points": pts, "rebounds": reb, "assists": ast,
                                "threes": _made(s.get("3PT")), "pra": pts + reb + ast}
    return out, teams


ESPN_NFL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"

# which box score column settles which bet, per ESPN stat group
NFL_COLS = {"passing": {"YDS": "pass_yds"},
            "rushing": {"YDS": "rush_yds"},
            "receiving": {"YDS": "rec_yds", "REC": "receptions"}}


def espn_nfl_day(day):
    """{normalised player name: stats} for finished NFL games on a date.

    Matched on name rather than id: this ledger carries nflverse ids while ESPN uses its own. A
    name appearing more than once in a day is dropped rather than guessed at, and nothing is
    voided from here -- team abbreviations differ between the two sources (LA against LAR, WAS
    against WSH), so an absence cannot be told from a naming mismatch. Unmatched bets stay open
    for the slower stats feed to settle.
    """
    ymd = str(day).replace("-", "")
    board = _espn(f"{ESPN_NFL}/scoreboard?dates={ymd}&limit=100")
    out, dupes = {}, set()
    for ev in (board.get("events") or []):
        comp = (ev.get("competitions") or [{}])[0]
        if not ((comp.get("status") or {}).get("type") or {}).get("completed"):
            continue
        try:
            summary = _espn(f"{ESPN_NFL}/summary?event={ev.get('id')}")
        except Exception:
            continue
        for side in ((summary.get("boxscore") or {}).get("players") or []):
            for grp in (side.get("statistics") or []):
                cols = NFL_COLS.get(str(grp.get("name") or "").lower())
                if not cols:
                    continue
                labels = [str(l).upper() for l in (grp.get("labels") or [])]
                for a in (grp.get("athletes") or []):
                    who = norm_name((a.get("athlete") or {}).get("displayName") or "")
                    vals = a.get("stats") or []
                    if not who or len(vals) != len(labels):
                        continue
                    row = dict(zip(labels, vals))
                    rec = out.setdefault(who, {})
                    if who in dupes:
                        continue
                    for col, stat in cols.items():
                        if col not in row:
                            continue
                        try:
                            v = float(str(row[col]).replace(",", ""))
                        except Exception:
                            continue
                        # the same name twice in one day is ambiguous, so neither is used
                        if stat in rec and rec[stat] != v:
                            dupes.add(who)
                        rec[stat] = v
    for who in dupes:
        out.pop(who, None)
    return out


def settle_nfl_espn(ledger, now, back_days=5):
    """Grade open NFL bets from ESPN box scores. Only positive matches; never voids."""
    days = sorted({r["date"] for r in ledger
                   if r["status"] == "open" and r["sport"] == "nfl"
                   and r["date"] <= now.strftime("%Y-%m-%d")
                   and r["date"] >= (now - pd.Timedelta(days=back_days)).strftime("%Y-%m-%d")})
    done = 0
    for day in days:
        try:
            stats = espn_nfl_day(day)
        except Exception as e:
            print(f"espn nfl box scores unavailable for {day}: {e}")
            continue
        if not stats:
            continue
        for rec in ledger:
            if rec["status"] != "open" or rec["sport"] != "nfl" or rec["date"] != day:
                continue
            val = (stats.get(norm_name(rec["player"])) or {}).get(rec["stat"])
            if val is None:
                continue          # left open on purpose; the stats feed is the backstop
            rec["actual"] = float(val)
            rec["status"] = "hit" if ((float(val) > rec["line"]) == (rec["side"] == "over")) else "miss"
            done += 1
        print(f"espn nfl settled {day}: {done} so far")
    return done


def settle_nba_espn(ledger, now, back_days=4):
    """Grade open NBA bets from ESPN box scores for the last few days."""
    days = sorted({r["date"] for r in ledger
                   if r["status"] == "open" and r["sport"] == "nba"
                   and r["date"] <= now.strftime("%Y-%m-%d")
                   and r["date"] >= (now - pd.Timedelta(days=back_days)).strftime("%Y-%m-%d")})
    done = 0
    for day in days:
        try:
            stats, teams = espn_nba_day(day)
        except Exception as e:
            print(f"espn box scores unavailable for {day}: {e}")
            continue
        if not stats:
            continue
        for rec in ledger:
            if rec["status"] != "open" or rec["sport"] != "nba" or rec["date"] != day:
                continue
            row = stats.get(pid(rec["player_id"]))
            if row is None:
                # only a no-show in a game that was actually played is a scratch
                if str(rec["team"]).upper() in teams:
                    rec["status"], rec["actual"] = "void", None
                    done += 1
                continue
            val = row.get(rec["stat"])
            if val is None:
                continue
            rec["actual"] = float(val)
            rec["status"] = "hit" if ((float(val) > rec["line"]) == (rec["side"] == "over")) else "miss"
            done += 1
        print(f"espn settled {day}: {done} so far")
    return done


# ---------------------------------------------------------------------------
# Learning from how the bets actually landed
#
# The model learns from box scores, which is the right place: every player, every stat, including
# the ones it correctly passed on. Graded bets are a far smaller and deliberately selected sample,
# so fitting to them early would be fitting to noise -- at a few dozen bets the confidence band on
# the hit rate is wide enough to contain a coin flip.
#
# What they can eventually say is whether a stated chance means what it claims. If the model says
# 60% and those bets land 53%, it is overclaiming, and that is a single number: a shift in log-odds
# applied to every stated chance. Shrinking the stated chance also shrinks the claimed edge, so an
# overclaiming model quietly stops finding bets rather than keeping the same picks at new numbers.
#
# It stays dormant until there is enough to fit, then fades in rather than switching on at a cliff.
# ---------------------------------------------------------------------------

MIN_GRADED = 300      # below this, no correction at all
FULL_AT = 600         # full strength here; between the two it ramps
MIN_SLOPE = 0.3       # the most the stated chances can ever be pulled toward even money
MAX_SLOPE = 1.0       # and they are never pushed away from it


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def shrink_chance(p, slope):
    """A stated chance pulled toward even money.

    Overconfidence is a claim too far from 50%, not a claim that is uniformly too high, so the
    correction scales the log-odds rather than shifting them: 50% stays 50%, and a 70% call moves
    further than a 55% one. A slope of 1 changes nothing.
    """
    if slope is None or slope == 1.0:
        return float(p)
    z = _logit(p) * float(slope)
    return float(1.0 / (1.0 + np.exp(-z)))


def _fit_slope(ps, hits):
    """The scaling of the log-odds that makes the stated chances add up to what actually happened."""
    def gap(a):
        return sum(shrink_chance(p, a) for p in ps) - sum(hits)
    # The ceiling is 1.0 on purpose: this correction can shrink a claim but never inflate one.
    # A record running ahead of its stated chances is far more likely to be a lucky stretch than a
    # genuinely underconfident model, and raising stated chances off a hot run is the exact mistake
    # the record exists to catch.
    lo, hi = MIN_SLOPE, 1.0
    if gap(lo) > 0:          # overclaiming beyond what any allowed slope can fix
        return lo
    if gap(hi) < 0:          # running ahead of its claims: leave it alone
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if gap(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def outcome_offset(ledger, min_graded=MIN_GRADED, full_at=FULL_AT):
    """Per sport: how far the stated chances have sat from the realised hit rate, if there is
    enough to say. Returns a dormant entry with a count when there is not."""
    out = {}
    for sp in ("nfl", "nba"):
        done = [r for r in ledger if r["sport"] == sp and r["status"] in ("hit", "miss")]
        n = len(done)
        if n < min_graded:
            out[sp] = dict(n=n, needed=min_graded - n, active=False, slope=1.0, applied=1.0)
            continue
        ps = [float(r["chance"]) for r in done]
        hits = [1.0 if r["status"] == "hit" else 0.0 for r in done]
        a = _fit_slope(ps, hits)
        w = min(1.0, n / float(full_at))
        out[sp] = dict(n=n, needed=0, active=True,
                       predicted=round(sum(ps) / n, 4), actual=round(sum(hits) / n, 4),
                       slope=round(float(a), 4), applied=round(1.0 + (float(a) - 1.0) * w, 4),
                       weight=round(w, 3))
    return out
