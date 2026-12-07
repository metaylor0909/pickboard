"""Builds every data file the site reads. Run by the scheduled workflow; safe to run by hand."""
import json, os, sys, traceback
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import ledger, nfl, nba, odds, weather
from common import write_json, clean, repick, market_offset as common_market_offset

OUT = os.environ.get("PB_OUT", os.path.join(os.path.dirname(__file__), "..", "data"))


def read(name):
    try:
        with open(os.path.join(OUT, name)) as f:
            return json.load(f)
    except Exception:
        return {}


def soon(games, now, hours=40):
    return any(now - pd.Timedelta(hours=4) < pd.Timestamp(g["time"]) < now + pd.Timedelta(hours=hours) for g in games)


def main():
    now = pd.Timestamp.now(tz="UTC")
    key = os.environ.get("ODDS_API_KEY", "").strip()
    propline_key = os.environ.get("PROPLINE_API_KEY", "").strip()
    # record whether each key is configured, never the key itself, so the page can say which prop
    # feed it is actually on rather than leaving it to be guessed from the output
    meta = dict(updated=now.strftime("%Y-%m-%dT%H:%M:%SZ"), sports={}, odds_source="the-odds-api" if key else "free files only",
                propline_key=bool(propline_key))
    nfl_season = now.year if now.month >= 8 else now.year - 1
    nba_season = now.year + 1 if now.month >= 10 else now.year
    budget = odds.Budget(read("odds_state.json"))
    active = ["nfl", "nba"]
    plan = [(s, s in active) for s in ("nfl", "nba")] + [("mlb", 4 <= now.month <= 10), ("tennis", True)]
    n_active = max(sum(1 for _, on in plan if on), 1)
    for sport, on in plan:
        prev = read(f"odds_{sport}.json")
        doc = prev
        try:
            if key:
                doc = odds.refresh(sport, key, prev, budget, now, on, n_active, propline_key=propline_key)
            if sport == "nfl" and (not doc or doc.get("source") != "the-odds-api" or not doc.get("events")):
                doc = odds.nflverse_events(nfl.games(), nfl_season, now)
        except Exception as e:
            traceback.print_exc()
            meta["sports"].setdefault(sport, {})["odds_error"] = str(e)[:200]
        if doc:
            write_json(os.path.join(OUT, f"odds_{sport}.json"), clean(doc))
            meta["sports"].setdefault(sport, {}).update(odds_source=doc.get("source"), odds_at=doc.get("fetched_at"), odds_events=len(doc.get("events", [])))
    calib = read("calibration.json") or {}
    # how far the stated chances have sat from the realised hit rate, read before the models run so
    # the correction is current. Kept out of calibration.json, which market_offset rewrites whole.
    try:
        outc = ledger.outcome_offset(ledger.migrate(ledger.load(os.path.join(OUT, "ledger.json"))))
    except Exception:
        traceback.print_exc()
        outc = {}
    lines = {}
    for sport in ("nfl", "nba"):
        try:
            lines[sport] = odds.prop_lines(read(f"odds_{sport}.json").get("props"))
        except Exception as e:
            traceback.print_exc()
            lines[sport] = {}
        meta["sports"].setdefault(sport, {})["prop_lines"] = len(lines[sport])
        meta["sports"][sport]["props_source"] = (read(f"odds_{sport}.json") or {}).get("props_source")
        meta["sports"][sport]["props_feed"] = (read(f"odds_{sport}.json") or {}).get("props_feed")

    docs, frames = {}, {}
    for sport, fn, season in (("nfl", nfl.run, nfl_season), ("nba", nba.run, nba_season)):
        try:
            def with_outcome(c):
                c = dict(c or {})
                c["__outcome__"] = outc.get(sport) or {}
                return c
            frames[sport], docs[sport], seen = fn(season, prop_lines=lines.get(sport),
                                                  calib=with_outcome(calib.get(sport)))
            # learn how far this model sits from the books, then redo the picks without that gap
            if sport == "nfl":
                # conditions at the venue, for the page. Not in the projections: see below.
                try:
                    wx = weather.slate(nfl.games(), [g["id"] for g in docs[sport]["games"]])
                    for g in docs[sport]["games"]:
                        if wx.get(g["id"]):
                            g["weather"] = wx[g["id"]]
                    print(f"weather: {sum(1 for v in wx.values() if not v.get('roofed'))} outdoor games")
                except Exception:
                    traceback.print_exc()
            new_calib = common_market_offset(seen, calib.get(sport))
            if new_calib:
                calib[sport] = new_calib
                mod = nfl if sport == "nfl" else nba
                repick(docs[sport], lines.get(sport), with_outcome(new_calib), mod.FLOORS_BET, mod.MIN_OPP_GAMES)
            write_json(os.path.join(OUT, f"{sport}.json"), docs[sport])
            meta["sports"].setdefault(sport, {}).update(ok=True, games=len(docs[sport]["games"]),
                                                        bets=sum(len(g.get("bets") or []) for g in docs[sport]["games"]))
        except Exception as e:
            traceback.print_exc()
            meta["sports"].setdefault(sport, {}).update(ok=False, error=str(e)[:200])

    # write down today's bets and settle the ones whose games have finished
    try:
        led, record, info = ledger.update(os.path.join(OUT, "ledger.json"),
                                          {sp: docs[sp]["games"] for sp in docs}, frames, now)
        write_json(os.path.join(OUT, "ledger.json"), clean(led))
        write_json(os.path.join(OUT, "record.json"), clean(record))
        meta["ledger"] = dict(added=info["added"], settled=info["settled"], total=len(led),
                              open=record["open"], graded=record["settled"])
    except Exception as e:
        traceback.print_exc()
        meta["ledger"] = dict(error=str(e)[:200])

    write_json(os.path.join(OUT, "outcomes.json"), clean(outc))
    meta["outcomes"] = outc
    write_json(os.path.join(OUT, "calibration.json"), clean(calib))
    meta["calibration"] = {sp: {k: v.get("offset") for k, v in (c or {}).items()} for sp, c in calib.items()}
    write_json(os.path.join(OUT, "odds_state.json"), dict(remaining=budget.remaining))
    meta["credits_remaining"] = budget.remaining
    write_json(os.path.join(OUT, "meta.json"), clean(meta))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
