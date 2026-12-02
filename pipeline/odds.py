"""Lines and prices. The Odds API when a key is set; for the NFL, the free nflverse schedule lines otherwise."""
import calendar, datetime as dt, json, os, urllib.parse, urllib.request
import pandas as pd

API = "https://api.the-odds-api.com"
BOOKS = os.environ.get("ODDS_BOOKS", "draftkings,fanduel,betmgm,betrivers,espnbet,hardrockbet,pinnacle,betonlineag,lowvig,bovada")
SPORT_KEYS = {"nfl": ["americanfootball_nfl"], "nba": ["basketball_nba"], "mlb": ["baseball_mlb"]}
PROP_MARKETS = {"nfl": "player_pass_yds,player_rush_yds,player_reception_yds,player_receptions",
                "nba": "player_points,player_rebounds,player_assists,player_threes,player_points_rebounds_assists"}


class Budget:
    """Keeps The Odds API use inside the monthly allowance."""
    def __init__(self, state):
        self.remaining = state.get("remaining")
        self.spent = 0

    def per_day(self, now):
        if self.remaining is None:
            return 15.0
        days_left = calendar.monthrange(now.year, now.month)[1] - now.day + 1
        return max(float(self.remaining) - 20, 0) / days_left


def call(path, key, budget, **params):
    params["apiKey"] = key
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "pickboard/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        rem = r.headers.get("x-requests-remaining")
        if rem is not None:
            budget.remaining = float(rem)
        return json.loads(r.read().decode())


def tennis_keys(key, budget):
    sports = call("/v4/sports", key, budget)      # free, does not use credits
    return [s["key"] for s in sports if s.get("group") == "Tennis" and s.get("active") and not s.get("has_outrights")]


def refresh(sport, key, prev, budget, now, has_game_soon, n_sports_active, want_props=True):
    """Decide whether to spend credits now. Returns the odds document for this sport (new or previous)."""
    last = pd.Timestamp(prev["fetched_at"]) if prev.get("fetched_at") and prev.get("source") == "the-odds-api" else None
    pulls_per_day = budget.per_day(now) / max(3.0 * n_sports_active, 3.0)
    interval_h = min(max(24.0 / max(pulls_per_day, 0.01), 0.5), 12.0)
    due = last is None or (now - last) >= pd.Timedelta(hours=interval_h)
    if not (has_game_soon and due):
        return prev
    keys = tennis_keys(key, budget) if sport == "tennis" else SPORT_KEYS[sport]
    events = []
    frm = (now - pd.Timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"); to = (now + pd.Timedelta(days=8)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for k in keys[:4]:
        events += call(f"/v4/sports/{k}/odds", key, budget, markets="h2h,spreads,totals", oddsFormat="american", dateFormat="iso",
                       bookmakers=BOOKS, commenceTimeFrom=frm, commenceTimeTo=to)
    doc = dict(source="the-odds-api", fetched_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"), events=events, props=prev.get("props", {}),
               props_fetched_at=prev.get("props_fetched_at"))
    # player props cost one credit per market per game, so only with a healthy balance and only for games in the next day
    if want_props and sport in PROP_MARKETS and (budget.remaining or 0) > float(os.environ.get("ODDS_PROPS_MIN_CREDITS", "2500")):
        plast = pd.Timestamp(doc["props_fetched_at"]) if doc.get("props_fetched_at") else None
        if plast is None or (now - plast) >= pd.Timedelta(hours=float(os.environ.get("ODDS_PROPS_EVERY_H", "3"))):
            props = {}
            for ev in events:
                t = pd.Timestamp(ev["commence_time"])
                if now - pd.Timedelta(hours=1) < t < now + pd.Timedelta(hours=26):
                    try:
                        props[ev["id"]] = call(f"/v4/sports/{ev['sport_key']}/events/{ev['id']}/odds", key, budget, markets=PROP_MARKETS[sport],
                                               oddsFormat="american", dateFormat="iso", bookmakers=BOOKS)
                    except Exception as e:
                        print(f"props failed for {ev['id']}: {e}")
            doc["props"] = props; doc["props_fetched_at"] = doc["fetched_at"]
    doc["remaining"] = budget.remaining
    return doc


def nflverse_events(games_df, season, now):
    """The free fallback: one consensus line per game from the nflverse schedule file, in the same shape as The Odds API."""
    from nfl import TEAMS
    g = games_df[(games_df.season == season) & games_df.home_score.isna() & games_df.spread_line.notna()].copy()
    g["kick"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for r in g.itertuples():
        home, away = TEAMS.get(r.home_team, r.home_team), TEAMS.get(r.away_team, r.away_team)
        mk = []
        if pd.notna(r.home_moneyline) and pd.notna(r.away_moneyline):
            mk.append(dict(key="h2h", last_update=stamp, outcomes=[dict(name=away, price=int(r.away_moneyline)), dict(name=home, price=int(r.home_moneyline))]))
        if pd.notna(r.home_spread_odds) and pd.notna(r.away_spread_odds):
            mk.append(dict(key="spreads", last_update=stamp, outcomes=[dict(name=away, price=int(r.away_spread_odds), point=float(r.spread_line)),
                                                                       dict(name=home, price=int(r.home_spread_odds), point=-float(r.spread_line))]))
        if pd.notna(r.total_line) and pd.notna(r.over_odds) and pd.notna(r.under_odds):
            mk.append(dict(key="totals", last_update=stamp, outcomes=[dict(name="Over", price=int(r.over_odds), point=float(r.total_line)),
                                                                      dict(name="Under", price=int(r.under_odds), point=float(r.total_line))]))
        if mk:
            out.append(dict(id=r.game_id, sport_key="americanfootball_nfl", sport_title="NFL", commence_time=r.kick.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            home_team=home, away_team=away, bookmakers=[dict(key="nflverse", title="Consensus line", last_update=stamp, markets=mk)]))
    return dict(source="nflverse", fetched_at=stamp, events=out, props={})
