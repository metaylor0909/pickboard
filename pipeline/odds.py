"""Lines and prices. The Odds API when a key is set; for the NFL, the free nflverse schedule lines otherwise."""
import calendar, datetime as dt, json, os, urllib.parse, urllib.request
import pandas as pd

API = "https://api.the-odds-api.com"
PROPLINE = "https://api.prop-line.com/v1"   # same response shape, billed per request, 1000/day free
BOOKS = os.environ.get("ODDS_BOOKS", "draftkings,fanduel,betmgm,betrivers,espnbet,hardrockbet,pinnacle,betonlineag,lowvig,bovada")
SPORT_KEYS = {"nfl": ["americanfootball_nfl"], "nba": ["basketball_nba"], "mlb": ["baseball_mlb"]}
# most-bet first: with few credits, breadth across games beats depth on one game
PROP_MARKETS = {"nfl": ["player_reception_yds", "player_rush_yds", "player_receptions", "player_pass_yds"],
                "nba": ["player_points", "player_points_rebounds_assists", "player_rebounds", "player_assists", "player_threes"]}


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


def propline_props(sport, key, now, horizon_h=120):
    """Every player prop for a sport in one request. PropLine mirrors The Odds API's shape and
    bills per request rather than per market, so one call covers the whole slate."""
    if sport not in PROP_MARKETS or not SPORT_KEYS.get(sport):
        return None
    params = dict(markets=",".join(PROP_MARKETS[sport]), oddsFormat="american", dateFormat="iso", apiKey=key)
    url = f"{PROPLINE}/sports/{SPORT_KEYS[sport][0]}/odds?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "pickboard/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        left = r.headers.get("X-Daily-Remaining")
        data = json.loads(r.read().decode())
    if not isinstance(data, list):
        raise ValueError("propline returned %s, expected a list" % type(data).__name__)
    # How many games the feed has at all, against how many carry props. NBA came back with five
    # events where NFL had thirteen, and these two numbers say whether that is the feed's coverage
    # or a market name of ours that it does not recognise.
    upcoming = None
    try:
        probe = dict(markets="h2h", oddsFormat="american", dateFormat="iso", apiKey=key)
        purl = f"{PROPLINE}/sports/{SPORT_KEYS[sport][0]}/odds?{urllib.parse.urlencode(probe)}"
        preq = urllib.request.Request(purl, headers={"Accept": "application/json", "User-Agent": "pickboard/1.0"})
        with urllib.request.urlopen(preq, timeout=60) as pr:
            pdata = json.loads(pr.read().decode())
        if isinstance(pdata, list):
            upcoming = len(pdata)
    except Exception as e:
        print(f"propline {sport}: event probe failed: {e}")

    per_market = {m: 0 for m in PROP_MARKETS[sport]}
    for ev in data:
        if not isinstance(ev, dict):
            continue
        here = {mk.get("key") for bk in (ev.get("bookmakers") or []) for mk in (bk.get("markets") or [])}
        for m in per_market:
            if m in here:
                per_market[m] += 1

    out, props_seen, dropped_early, dropped_late = {}, 0, 0, 0
    for ev in data:
        if not isinstance(ev, dict) or not ev.get("id") or not ev.get("commence_time"):
            continue
        t = pd.Timestamp(ev["commence_time"])
        if t <= now + pd.Timedelta(minutes=30):
            dropped_early += 1
            continue
        if t >= now + pd.Timedelta(hours=horizon_h):
            dropped_late += 1
            continue
        for bk in (ev.get("bookmakers") or []):
            for mk in (bk.get("markets") or []):
                if mk.get("key") in PROP_MARKETS[sport] and any(
                        o.get("description") and o.get("point") is not None for o in (mk.get("outcomes") or [])):
                    props_seen += 1
        out[ev["id"]] = ev
    if not props_seen:
        raise ValueError("propline returned no usable prop outcomes")
    print(f"propline {sport}: {len(out)} games, {props_seen} prop markets, daily remaining {left}")
    # so a thin slate can be told apart from a thin feed without reading build logs
    propline_props.last = dict(returned=len(data), kept=len(out), started_or_imminent=dropped_early,
                               beyond_horizon=dropped_late, horizon_h=horizon_h, daily_remaining=left,
                               upcoming_events=upcoming, events_per_market=per_market)
    return out


def refresh(sport, key, prev, budget, now, has_game_soon, n_sports_active, want_props=True, propline_key=None):
    """Decide whether to spend credits now. Returns the odds document for this sport (new or previous)."""
    last = pd.Timestamp(prev["fetched_at"]) if prev.get("fetched_at") and prev.get("source") == "the-odds-api" else None
    pulls_per_day = budget.per_day(now) / max(3.0 * n_sports_active, 3.0)
    interval_h = min(max(24.0 / max(pulls_per_day, 0.01), 0.5), 12.0)
    due = last is None or (now - last) >= pd.Timedelta(hours=interval_h)
    if has_game_soon and due:
        keys = tennis_keys(key, budget) if sport == "tennis" else SPORT_KEYS[sport]
        events = []
        frm = (now - pd.Timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"); to = (now + pd.Timedelta(days=8)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for k in keys[:4]:
            events += call(f"/v4/sports/{k}/odds", key, budget, markets="h2h,spreads,totals", oddsFormat="american", dateFormat="iso",
                           bookmakers=BOOKS, commenceTimeFrom=frm, commenceTimeTo=to)
        doc = dict(source="the-odds-api", fetched_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"), events=events, props=prev.get("props", {}),
                   props_fetched_at=prev.get("props_fetched_at"))
    else:
        # game lines are still fresh, but prop lines are on their own clock
        if prev.get("source") != "the-odds-api" or not prev.get("events"):
            return prev
        doc = dict(prev)
        events = doc["events"]
    # player props cost one credit per market per game, so only with a healthy balance and only for games in the next day
    if want_props and sport in PROP_MARKETS and propline_key:
        try:
            got = propline_props(sport, propline_key, now)
            got = compact_props(got, events) if got else got
            if got:
                # Merge, never replace. NBA props are posted close to tip, so an afternoon run
                # catches the evening slate and a late-evening one finds only the games still to
                # start -- and a wholesale replace threw away everything the earlier run had.
                # Events that have already started are dropped: a line nobody can still bet is
                # noise, and dropping them keeps the stored set bounded.
                stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
                for ev in got.values():
                    ev["captured_at"] = stamp
                merged = {}
                for k, v in (doc.get("props") or {}).items():
                    try:
                        if pd.Timestamp(v.get("commence_time")) > now:
                            merged[k] = v
                    except Exception:
                        continue
                merged.update(got)
                doc["props"] = merged
                doc["props_fetched_at"] = stamp
                doc["props_source"] = "propline"
                doc["props_games"] = len(merged)
                feed = dict(getattr(propline_props, "last", None) or {})
                feed["held"] = len(merged)
                doc["props_feed"] = feed
                want_props = False          # no need to spend Odds API credits as well
        except Exception as e:
            print(f"propline unavailable for {sport}, falling back to the odds api: {e}")
    if want_props and sport in PROP_MARKETS:
        plast = pd.Timestamp(doc["props_fetched_at"]) if doc.get("props_fetched_at") else None
        # Props are the expensive part: one credit buys one market for one game, so a 15-game slate
        # costs more than a free-tier day. Spending a little every few hours bought one game at a
        # time and those games had tipped off before the next run, so the credits bought nothing.
        # Gather once a day instead and put the whole day's allowance on one slate.
        every = pd.Timedelta(hours=float(os.environ.get("ODDS_PROPS_EVERY_H", "20")))
        if plast is None or (now - plast) >= every:
            markets = PROP_MARKETS[sport]
            # spend what the month can spare, keeping a reserve for game lines, and split it between
            # the sports that want props so the first one through does not take the whole day
            afford = max(int(budget.per_day(now) / len(PROP_MARKETS)), 1)
            # only games you could still bet: a line for a game about to tip expires before it is any
            # use, so leave a couple of hours to act on it
            soon = sorted([e for e in events if now + pd.Timedelta(hours=2) < pd.Timestamp(e["commence_time"]) < now + pd.Timedelta(hours=14)],
                          key=lambda e: e["commence_time"])
            # don't spend the day's allowance on a one-game evening and have none left for the slate
            if len(soon) < min(3, len(events)):
                soon = []
            # one credit buys one market for one game, so give every game the headline market
            # before giving any game a second one
            assign, left = {}, afford
            for m in markets:
                for ev in soon:
                    if left <= 0:
                        break
                    assign.setdefault(ev["id"], []).append(m)
                    left -= 1
                if left <= 0:
                    break
            props = dict(doc.get("props") or {})
            by_id = {e["id"]: e for e in soon}
            for eid, mks in assign.items():
                ev = by_id[eid]
                try:
                    props[eid] = call(f"/v4/sports/{ev['sport_key']}/events/{eid}/odds", key, budget,
                                      markets=",".join(mks), oddsFormat="american", dateFormat="iso", bookmakers=BOOKS)
                except Exception as e:
                    print(f"props failed for {eid}: {e}")
            # drop props for games that have started
            # a line for a game already under way is no use, so drop it
            doc["props"] = {k: v for k, v in props.items()
                            if any(e["id"] == k and pd.Timestamp(e["commence_time"]) > now for e in events)}
            if soon:
                doc["props_fetched_at"] = doc["fetched_at"]
            doc["props_source"] = "the-odds-api"
            doc["props_games"] = len(doc["props"])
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


# ---------- turning a props feed into usable lines ----------
def _dec(american):
    a = float(american)
    return 1 + a / 100.0 if a > 0 else 1 + 100.0 / abs(a)


def devig2(q1, q2):
    """Strip the margin from a two-sided market. Power method away from the middle, where it fits better."""
    s = q1 + q2
    if not (q1 > 0 and q2 > 0) or s <= 0:
        return None
    m1 = q1 / s
    if s <= 1.0001 or 0.3 <= m1 <= 0.7:
        return m1
    lo, hi = 1.0, 2.0
    f = lambda k: q1 ** k + q2 ** k - 1
    for _ in range(40):
        if f(hi) <= 0:
            break
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return q1 ** ((lo + hi) / 2)


SHARP_W = {"pinnacle": 0.5, "circasports": 0.2, "betonlineag": 0.1, "lowvig": 0.1}


def _am(p):
    """A fair American price for a probability, carrying no margin."""
    p = min(max(float(p), 0.001), 0.999)
    return -round(100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def compact_props(props_by_event, events):
    """Shrink the prop payload to what the page actually needs.

    A per-request feed returns every book's every price, which came to 23MB for a single night --
    downloaded in full by a phone on the game list. The page only ever shows the market's blended
    chance, so the books are collapsed here into one synthetic consensus book holding the agreed
    line at its no-vig price. The shape stays the one the page already parses, and the result is
    re-keyed onto the matching odds-feed event id, because a props feed numbers its own games and
    the page looks them up by the id the odds feed gave.
    """
    import collections, re

    def norm(s):
        # the same normalisation prop_lines uses, so a game matches in both places or neither
        s = re.sub(r"[^a-z ]", "", str(s).lower().replace("-", " "))
        s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
        return re.sub(r"\s+", " ", s).strip()

    by_teams = {}
    for e in (events or []):
        by_teams[(norm(e.get("away_team") or ""), norm(e.get("home_team") or ""))] = e

    out = {}
    for ev in (props_by_event or {}).values():
        key = (norm(ev.get("away_team") or ""), norm(ev.get("home_team") or ""))
        target = by_teams.get(key)
        if not target:
            continue                      # no game to hang it on, so the page could never show it
        agg = collections.defaultdict(list)
        books = collections.defaultdict(set)
        for bk in (ev.get("bookmakers") or []):
            for mk in (bk.get("markets") or []):
                sides = collections.defaultdict(dict)
                for o in (mk.get("outcomes") or []):
                    if o.get("description") is None or o.get("point") is None:
                        continue
                    sides[(o["description"], float(o["point"]))][o.get("name")] = o.get("price")
                for (who, point), pr in sides.items():
                    if "Over" not in pr or "Under" not in pr:
                        continue
                    try:
                        pv = devig2(1 / _dec(pr["Over"]), 1 / _dec(pr["Under"]))
                    except Exception:
                        continue
                    if pv is None:
                        continue
                    agg[(mk["key"], who, point)].append(pv)
                    books[(mk["key"], who)].add(bk.get("key"))
        # keep the line the most books post, and blend their no-vig chances for it
        best = {}
        for (market, who, point), ps in agg.items():
            cur = best.get((market, who))
            if cur is None or len(ps) > cur[1]:
                best[(market, who)] = (point, len(ps), sum(ps) / len(ps))
        markets = collections.defaultdict(list)
        for (market, who), (point, n, pv) in best.items():
            # n is how many books posted this exact number, which is what the page reports
            markets[market].append({"name": "Over", "description": who, "point": point, "price": _am(pv), "n_books": n})
            markets[market].append({"name": "Under", "description": who, "point": point, "price": _am(1 - pv), "n_books": n})
        if not markets:
            continue
        n_books = max((len(v) for v in books.values()), default=0)
        out[target["id"]] = {
            "id": target["id"],
            "sport_key": ev.get("sport_key") or target.get("sport_key"),
            "commence_time": target.get("commence_time") or ev.get("commence_time"),
            "away_team": target.get("away_team"), "home_team": target.get("home_team"),
            "bookmakers": [{"key": "consensus", "title": "Consensus of %d books" % n_books, "n_books": n_books,
                            "markets": [{"key": k, "outcomes": v} for k, v in markets.items()]}],
        }
    return out


def prop_lines(props_by_event):
    """{(normalised player, market key): {point, p_over, books}} from the posted prop markets.
    The point kept is the one the most books agree on, and p_over is their blended no-vig chance."""
    import collections, re

    def norm(s):
        s = re.sub(r"[^a-z ]", "", str(s).lower().replace("-", " "))
        s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
        return re.sub(r"\s+", " ", s).strip()

    raw = collections.defaultdict(list)
    for ev in (props_by_event or {}).values():
        game = (norm(ev.get("away_team") or ""), norm(ev.get("home_team") or ""))
        for bk in (ev.get("bookmakers") or []):
            for mk in (bk.get("markets") or []):
                sides = collections.defaultdict(dict)
                for o in (mk.get("outcomes") or []):
                    if o.get("description") is None or o.get("point") is None:
                        continue
                    sides[(norm(o["description"]), float(o["point"]))][o.get("name")] = o.get("price")
                    if o.get("n_books"):
                        sides[(norm(o["description"]), float(o["point"]))]["n"] = int(o["n_books"])
                for (who, point), pr in sides.items():
                    if "Over" not in pr or "Under" not in pr:
                        continue
                    try:
                        p = devig2(1 / _dec(pr["Over"]), 1 / _dec(pr["Under"]))
                    except Exception:
                        continue
                    if p is None:
                        continue
                    raw[(game, who, mk["key"])].append((point, p, bk.get("key"), int(pr.get("n") or bk.get("n_books") or 1)))

    out = collections.defaultdict(dict)
    for (game, who, market), rows in raw.items():
        counts = collections.Counter(r[0] for r in rows)
        point = counts.most_common(1)[0][0]
        at = [r for r in rows if r[0] == point]
        # a consensus entry is already the blend of many books, so it stands on its own; anything
        # else needs a second book agreeing on the same number before it is worth trusting
        # a consensus entry is already the blend of many books, but it only stands on its own if it
        # rests on at least two of them -- the same bar a raw feed has to clear
        pre = [r for r in at if r[2] == "consensus" and r[3] >= 2]
        if len(at) < 2 and not pre:
            continue
        tw = sum(SHARP_W.get(b, 0.1) for _, _, b, _ in at)
        p = sum(SHARP_W.get(b, 0.1) * pr for _, pr, b, _ in at) / tw
        n = max(sum(nb for _, _, _, nb in pre), len(at)) if pre else len(at)
        out[game][(who, market)] = dict(point=point, p_over=round(float(p), 4), books=n)
    return dict(out)
