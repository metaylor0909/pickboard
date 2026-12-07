"""Weather at the venue, for games played outdoors.

Two jobs. For upcoming games it fetches the forecast at kickoff, so the page can say what the
conditions will be. For past games it backfills the same two measures from an archive, so a wind
or rain term can be tested on seasons it was not fitted on rather than taken on faith.

Only wind speed and precipitation are collected. Temperature was left out: the effect that shows up
in raw splits is mostly late-season northern teams playing each other, which the opponent terms
already carry, and a thermometer reading adds a column that invites a term nobody can justify.

Venues are keyed by the schedule's own stadium_id, which survives a renaming (JAX00 covers both
TIAA Bank and EverBank) and handles neutral sites and the international games. Coordinates are
venue-area, to about a kilometre: wind and rain do not vary meaningfully across a car park, so
chasing more precision than that would be false confidence. A venue missing from this table gets
no weather rather than a guess, and a roofed game gets none by definition.
"""

import json
import urllib.parse
import urllib.request

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"

# stadium_id -> (latitude, longitude). Open-air and retractable venues only.
STADIUMS = {
    "NYC01": (40.81, -74.07),   # MetLife, East Rutherford
    "KAN00": (39.05, -94.48),   # Arrowhead, Kansas City
    "PHI00": (39.90, -75.17),   # Lincoln Financial, Philadelphia
    "BUF00": (42.77, -78.79),   # Highmark, Orchard Park
    "BOS00": (42.09, -71.26),   # Gillette, Foxborough
    "BAL00": (39.28, -76.62),   # M&T Bank, Baltimore
    "SEA00": (47.60, -122.33),  # Lumen, Seattle
    "PIT00": (40.45, -80.02),   # Acrisure, Pittsburgh
    "GNB00": (44.50, -88.06),   # Lambeau, Green Bay
    "TAM00": (27.98, -82.50),   # Raymond James, Tampa
    "SFO01": (37.40, -121.97),  # Levi's, Santa Clara
    "DEN00": (39.74, -105.02),  # Empower Field, Denver
    "CHI98": (41.86, -87.62),   # Soldier Field, Chicago
    "NAS00": (36.17, -86.77),   # Nissan, Nashville
    "CAR00": (35.23, -80.85),   # Bank of America, Charlotte
    "CIN00": (39.10, -84.52),   # Paycor, Cincinnati
    "MIA00": (25.96, -80.24),   # Hard Rock, Miami Gardens
    "WAS00": (38.91, -76.86),   # Northwest Stadium, Landover
    "CLE00": (41.51, -81.70),   # Huntington Bank Field, Cleveland
    "JAX00": (30.32, -81.64),   # EverBank, Jacksonville
    "LAX99": (34.01, -118.29),  # LA Memorial Coliseum
    "OAK00": (37.75, -122.20),  # Oakland Coliseum
    "ATL97": (33.76, -84.40),   # Mercedes-Benz, Atlanta (retractable)
    "LAX97": (33.86, -118.26),  # Dignity Health Sports Park, Carson
    "IND00": (39.76, -86.16),   # Lucas Oil, Indianapolis (retractable)
    "PHO00": (33.53, -112.26),  # State Farm, Glendale (retractable)
    "DAL00": (32.75, -97.09),   # AT&T, Arlington (retractable)
    "HOU00": (29.68, -95.41),   # NRG, Houston (retractable)
    "SDG00": (32.78, -117.12),  # Qualcomm, San Diego
    "LON00": (51.56, -0.28),    # Wembley, London
    "LON01": (51.46, -0.34),    # Twickenham, London
    "LON02": (51.60, -0.07),    # Tottenham Hotspur, London
    "MEX00": (19.30, -99.15),   # Estadio Azteca, Mexico City
    "FRA00": (50.07, 8.65),     # Deutsche Bank Park, Frankfurt
    "GER00": (48.22, 11.62),    # Allianz Arena, Munich
    "SAO00": (-23.55, -46.47),  # Arena Corinthians, Sao Paulo
    "RIO00": (-22.91, -43.23),  # Maracana, Rio de Janeiro
}

ROOFED = ("dome", "closed")


def _get(url, timeout=90):
    req = urllib.request.Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "pickboard/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _hourly(base, lat, lon, start, end, extra=None):
    p = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
         "hourly": "wind_speed_10m,precipitation", "wind_speed_unit": "mph",
         "precipitation_unit": "inch", "timezone": "UTC"}
    p.update(extra or {})
    d = _get(f"{base}?{urllib.parse.urlencode(p)}")
    h = d.get("hourly") or {}
    times, wind, rain = h.get("time") or [], h.get("wind_speed_10m") or [], h.get("precipitation") or []
    out = {}
    for i, t in enumerate(times):
        w = wind[i] if i < len(wind) else None
        r = rain[i] if i < len(rain) else None
        out[str(t)[:13]] = (w, r)        # keyed to the hour, e.g. 2026-12-07T18
    return out


def archive_hours(lat, lon, start, end):
    """Hourly wind (mph) and precipitation (inches) for a past date range."""
    return _hourly(ARCHIVE, lat, lon, start, end)


def forecast_hours(lat, lon, start, end):
    """The same, forecast forward. Past kickoffs in the window come back as recorded values."""
    return _hourly(FORECAST, lat, lon, start, end, {"past_days": 2, "forecast_days": 16})


def at_kickoff(hours, kickoff_utc):
    """Conditions in the hour a game starts, and the one after, since games run about three hours.

    Averaging the two is closer to what a game actually played through than a single reading at
    the whistle, and it costs nothing: both hours are already in the response.
    """
    import pandas as pd
    t = pd.Timestamp(kickoff_utc)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    keys = [t.strftime("%Y-%m-%dT%H"), (t + pd.Timedelta(hours=2)).strftime("%Y-%m-%dT%H")]
    got = [hours[k] for k in keys if k in hours]
    got = [(w, r) for w, r in got if w is not None or r is not None]
    if not got:
        return None
    winds = [w for w, _ in got if w is not None]
    rains = [r for _, r in got if r is not None]
    return {"wind": round(sum(winds) / len(winds), 1) if winds else None,
            "rain": round(sum(rains) / len(rains), 3) if rains else None}


def venue(stadium_id, roof):
    """The coordinates to ask about, or None when weather cannot reach the field."""
    if str(roof).lower() in ROOFED:
        return None
    return STADIUMS.get(str(stadium_id).strip())


def slate(games, ids):
    """{game_id: conditions} for the games named, forecast at kickoff.

    One request per venue rather than per game, so a full NFL week costs about fifteen calls. A
    roofed game is marked as such instead of being left blank, so the page can say "indoors"
    rather than going quiet and leaving it ambiguous whether anything was checked.
    """
    import pandas as pd

    want = set(str(i) for i in ids)
    g = games[games.game_id.astype(str).isin(want)].copy()
    if not len(g):
        return {}
    g["kick"] = pd.to_datetime(g.gameday.astype(str) + " " + g.gametime.fillna("13:00").astype(str),
                               errors="coerce")
    g = g[g.kick.notna()]

    out, groups = {}, {}
    for r in g.itertuples():
        spot = venue(r.stadium_id, r.roof)
        if spot is None:
            out[str(r.game_id)] = {"roofed": True}
            continue
        groups.setdefault(spot, []).append(r)

    for (lat, lon), rows in groups.items():
        start = (min(r.kick for r in rows) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        end = (max(r.kick for r in rows) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            hours = forecast_hours(lat, lon, start, end)
        except Exception as e:
            print(f"weather forecast failed for {lat},{lon}: {e}")
            continue
        for r in rows:
            kick = pd.Timestamp(r.kick).tz_localize("America/New_York", nonexistent="shift_forward",
                                                    ambiguous=True).tz_convert("UTC")
            got = at_kickoff(hours, kick)
            if got:
                out[str(r.game_id)] = got
    return out
