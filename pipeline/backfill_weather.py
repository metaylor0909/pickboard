"""One-off: collect wind and rain for every outdoor NFL game since 2016.

Run in CI, where the weather archive is reachable. Writes data/weather_history.json so a wind or
rain term can be tested on seasons it was not fitted on. Grouped by venue and season to keep each
request small, and it picks up where it left off, so a rerun costs nothing for what is already
stored.
"""

import json
import os
import sys
import time

import pandas as pd

import nfl
import weather

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PATH = os.path.join(OUT, "weather_history.json")
FROM_SEASON = int(os.environ.get("WEATHER_FROM_SEASON", "2016"))


def main():
    store = {}
    if os.path.exists(PATH):
        with open(PATH) as f:
            store = json.load(f)
    print(f"already stored: {len(store)} games")

    g = nfl.games()
    g = g[(g.season >= FROM_SEASON) & g.gameday.notna()].copy()
    g["kick"] = pd.to_datetime(g.gameday.astype(str) + " " + g.gametime.fillna("13:00").astype(str),
                               errors="coerce")
    g = g[g.kick.notna()]

    todo = []
    for r in g.itertuples():
        if r.game_id in store:
            continue
        if weather.venue(r.stadium_id, r.roof) is None:
            store[r.game_id] = {"roofed": True}      # recorded so it is not asked about again
            continue
        todo.append(r)
    print(f"to fetch: {len(todo)} games across {len({r.stadium_id for r in todo})} venues")

    groups = {}
    for r in todo:
        groups.setdefault((r.stadium_id, r.season), []).append(r)

    done = fails = 0
    for i, ((sid, season), rows) in enumerate(sorted(groups.items()), 1):
        lat, lon = weather.venue(sid, rows[0].roof)
        start = min(r.kick for r in rows).strftime("%Y-%m-%d")
        end = (max(r.kick for r in rows) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            hours = weather.archive_hours(lat, lon, start, end)
        except Exception as e:
            print(f"  {sid} {season}: {e}")
            fails += 1
            time.sleep(2)
            continue
        for r in rows:
            # the schedule's kickoff is US Eastern; the archive is asked for UTC
            kick = pd.Timestamp(r.kick).tz_localize("America/New_York", nonexistent="shift_forward",
                                                    ambiguous=True).tz_convert("UTC")
            got = weather.at_kickoff(hours, kick)
            if got:
                store[r.game_id] = got
                done += 1
        if i % 20 == 0:
            print(f"  {i}/{len(groups)} venue-seasons, {done} games")
            with open(PATH, "w") as f:
                json.dump(store, f, sort_keys=True)
        time.sleep(0.35)          # polite to a free service

    with open(PATH, "w") as f:
        json.dump(store, f, sort_keys=True)
    real = {k: v for k, v in store.items() if not v.get("roofed")}
    print(f"wrote {PATH}: {len(store)} entries, {len(real)} with weather, {fails} failed groups")
    return 1 if (fails and not done) else 0


if __name__ == "__main__":
    sys.exit(main())
