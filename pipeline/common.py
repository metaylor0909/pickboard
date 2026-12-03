"""Shared helpers for the Pick Board pipeline."""
import io, json, math, os, re, time, urllib.request
import numpy as np
import pandas as pd

CACHE = os.environ.get("PB_CACHE", os.path.join(os.path.dirname(__file__), "..", ".cache"))
NQ = 101  # points kept for each outcome curve


def fetch(url, name, max_age_h=6, binary=True):
    """Download a file, reusing a local copy when it is fresh. Returns the path."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and (time.time() - os.path.getmtime(path)) < max_age_h * 3600:
        return path
    req = urllib.request.Request(url, headers={"User-Agent": "pickboard/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    return path


def pid(v):
    """A player id as a stable string. Pandas promotes an id column holding gaps to float, so the
    same player arrives as 1966 from one frame and 1966.0 from another; left alone, the two never
    join and every settled bet is written off as a scratch."""
    s = str(v).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def norm_name(s):
    s = re.sub(r"[^a-z ]", "", str(s).lower().replace("-", " "))
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def ew_prior(series_by_player, halflife):
    """Exponentially weighted mean of each player's EARLIER games (no peeking)."""
    return series_by_player.transform(lambda s: s.shift().ewm(halflife=halflife, min_periods=1).mean())


def ew_sum_prior(series_by_player, halflife):
    return series_by_player.transform(lambda s: s.shift().ewm(halflife=halflife, min_periods=1).sum())


def ratio_curves(proj, actual, n_buckets=3):
    """Outcome curves: how actual results spread around a projection, by projection size."""
    proj = np.asarray(proj, float); actual = np.asarray(actual, float)
    ok = np.isfinite(proj) & np.isfinite(actual) & (proj > 0)
    proj, actual = proj[ok], actual[ok]
    edges = np.quantile(proj, np.linspace(0, 1, n_buckets + 1))[1:-1]
    b = np.searchsorted(edges, proj)
    qs = np.linspace(0, 1, NQ)
    curves = [np.round(np.quantile(actual[b == i] / proj[b == i], qs), 4).tolist() for i in range(n_buckets)]
    return {"edges": [round(float(e), 2) for e in edges], "curves": curves}


def count_curve(proj, actual):
    """For small whole-number stats (catches, threes, assists): spread around the projection as a
    negative binomial, with one dispersion number k fitted from past results (variance = m + m*m/k)."""
    proj = np.asarray(proj, float); actual = np.asarray(actual, float)
    ok = np.isfinite(proj) & np.isfinite(actual) & (proj > 0)
    proj, actual = proj[ok], actual[ok]
    extra = float(((actual - proj) ** 2 - proj).sum())
    k = float((proj ** 2).sum()) / extra if extra > 0 else 200.0
    return {"nb_k": round(min(max(k, 0.5), 200.0), 3)}


def nb_p_over(mean, k, line):
    top = int(np.floor(line))
    p = (k / (k + mean)) ** k
    cdf = p
    for n in range(top):
        p = p * (n + k) / (n + 1) * mean / (k + mean)
        cdf += p
    return float(1 - cdf)


def p_over(curves, proj, line, integer=True):
    """Chance the outcome beats the line, from the outcome curve for this projection size."""
    if not (proj > 0):
        return float("nan")
    if "nb_k" in curves:
        return nb_p_over(proj, curves["nb_k"], line)
    b = int(np.searchsorted(curves["edges"], proj))
    vals = np.asarray(curves["curves"][b]) * proj
    if integer:
        vals = np.round(vals)
    return float((vals > line).mean())


def mid_line(curves, proj):
    """The half-point line a projection splits most evenly: the line a book would be near."""
    best, gap = 0.5, 9.0
    L = 0.5
    while L < proj * 2.5 + 3:
        g = abs(p_over(curves, proj, L) - 0.5)
        if g < gap:
            gap, best = g, L
        L += 1.0
    return round(best, 1)


def fit_terms(base, actual, terms, clamp=None):
    """Least squares for actual = base * (a + sum of coef_k * term_k). Returns {"a": .., **coefs}."""
    keys = list(terms)
    cols = [np.asarray(base, float)] + [np.asarray(base, float) * np.asarray(terms[k], float) for k in keys]
    coef = np.linalg.lstsq(np.column_stack(cols), np.asarray(actual, float), rcond=None)[0]
    out = {"a": round(float(coef[0]), 3)}
    for i, k in enumerate(keys):
        lo, hi = (clamp or {}).get(k, (-2.0, 2.0))
        out[k] = round(float(min(max(coef[i + 1], lo), hi)), 3)
    return out


def apply_terms(base, w, terms):
    """The projection those coefficients describe."""
    v = np.asarray(base, float) * w["a"]
    for k, t in terms.items():
        v = v + np.asarray(base, float) * w.get(k, 0.0) * np.asarray(t, float)
    return v


def pick_bets(players, stats_meta, weights, curves, floors, min_opp_games, lines=None,
              min_edge=0.04, max_edge=0.12, cap_per_player=2, calib=None):
    """The bets this model claims, always at the line the books actually post. Without a posted
    line there is no bet: comparing a projection with a line nobody offers proves nothing."""
    lines = lines or {}
    calib = calib or {}
    out, out_far, seen = [], [], []
    for pl in players:
        if re.search(r"\bout\b|doubtful|missed", str(pl.get("status") or ""), re.I):
            continue
        who = norm_name(pl["name"])
        got = 0
        for key, x in sorted(pl["stats"].items(), key=lambda kv: -(kv[1]["proj"])):
            if x.get("opp_games", 0) < min_opp_games or x["proj"] < floors.get(key, 0):
                continue
            posted = lines.get((who, stats_meta[key]["market"]))
            if not posted:
                continue
            cv = curves[key]
            line = posted["point"]
            raw = p_over(cv, x["proj"], line)
            mkt_over = posted["p_over"]
            seen.append((key, raw, mkt_over))
            # this model reads low against the books on every stat; that standing gap is its own
            # bias, so it is removed before anything is called an edge
            c = calib.get(key) or {}
            # trust the correction in proportion to how much of it has been measured
            shrink = min(1.0, float(c.get("n", 0)) / 15.0)
            p_over_model = min(max(raw - c.get("offset", 0.0) * shrink, 0.01), 0.99)
            over = p_over_model >= mkt_over
            chance = p_over_model if over else 1 - p_over_model
            ref = mkt_over if over else 1 - mkt_over
            # If the graded record says this model overclaims, pull every stated chance toward
            # what actually happened. It applies to the chance of the side being bet, not to the
            # over, so it cannot flip a pick -- it shrinks the claimed edge, and an overclaiming
            # model stops finding bets instead of restating the same ones at new numbers. Dormant
            # until the record is long enough to fit; see ledger.outcome_offset.
            oc = calib.get("__outcome__") or {}
            slope = float(oc.get("applied") or 1.0)
            if slope != 1.0:
                z = math.log(chance / (1 - chance)) * slope
                chance = min(max(1.0 / (1.0 + math.exp(-z)), 0.01), 0.99)
            edge = chance - ref
            if edge > max_edge:
                # the books see role and minutes first; a gap this wide is this model missing
                # something, not an edge, so it is recorded as a disagreement and not bet
                out_far.append(dict(player=pl["name"], stat=key, label=stats_meta[key]["label"], line=line,
                                    side="over" if over else "under", chance=round(chance, 4), ref=round(ref, 4)))
                continue
            if edge < min_edge or got >= cap_per_player:
                continue
            got += 1
            out.append(dict(player_id=str(pl["id"]), player=pl["name"], team=pl["team"], opp=pl["opp"],
                            stat=key, label=stats_meta[key]["label"], line=line, side="over" if over else "under",
                            chance=chance, ref=ref, edge=edge, proj=x["proj"], books=posted["books"],
                            usual=x["base"] * weights[key]["a"]))
    return sorted(out, key=lambda b: -b["edge"]), out_far, seen


def market_offset(seen, stored=None, halflife_runs=6.0, min_n=12):
    """How far this model's chances sit from the books', per stat, smoothed across runs."""
    import statistics
    stored = dict(stored or {})
    by = {}
    for stat, raw, mkt in seen:
        by.setdefault(stat, []).append(raw - mkt)
    pooled = [d for v in by.values() for d in v]
    pooled_med = statistics.median(pooled) if len(pooled) >= min_n else None
    out = {}
    for stat in set(list(by) + list(stored)):
        obs = by.get(stat, [])
        now = statistics.median(obs) if len(obs) >= min_n else pooled_med
        prev = stored.get(stat, {})
        if now is None:
            out[stat] = prev
            continue
        w = 1 - 0.5 ** (1 / halflife_runs)
        off = prev.get("offset", now) * (1 - w) + now * w if prev else now
        n = int(prev.get("n", 0)) + len(obs)
        out[stat] = dict(offset=round(float(off), 4), last=round(float(now), 4), n=n,
                         applied=round(float(off * min(1.0, n / 15.0)), 4))
    return {k: v for k, v in out.items() if v}


def repick(doc, lines_by_game, calib, floors, min_opp_games):
    """Redo the bet selection on an already-built slate. Cheap: the projections are done,
    only the line comparison changes."""
    meta = {k: dict(label=v["label"], market=v["market"]) for k, v in doc["stats"].items()}
    for g in doc["games"]:
        key = (norm_name(g["away"]), norm_name(g["home"]))
        bets, far, _ = pick_bets(g.get("players") or [], meta, doc["weights"], doc["curves"],
                                 floors, min_opp_games, (lines_by_game or {}).get(key), calib=calib)
        g["bets"], g["far_from_market"] = clean(bets), clean(far)
    doc["calibration"] = calib or {}
    return doc


def calibration(curves, proj, actual, mults=(0.6, 0.8, 1.0, 1.25, 1.6)):
    """Check predicted chances against what happened, at lines set around each projection."""
    rows = []
    for m in mults:
        line = np.floor(proj * m) + 0.5
        pred = np.array([p_over(curves, p, l) for p, l in zip(proj, line)])
        rows.append(pd.DataFrame({"pred": pred, "hit": (actual > line).astype(float)}))
    d = pd.concat(rows)
    d["bin"] = pd.cut(d.pred, [0, .2, .35, .45, .55, .65, .8, 1.0], include_lowest=True)
    t = d.groupby("bin", observed=True).agg(n=("hit", "size"), predicted=("pred", "mean"), actual=("hit", "mean"))
    return t


def matchup_check(curves, neutral, proj, factor, actual):
    """Does the matchup move real results? Share of games over the matchup-blind line, easiest vs hardest fifth."""
    neutral, proj, factor, actual = (np.asarray(v, float) for v in (neutral, proj, factor, actual))
    line = np.floor(neutral) + 0.5
    hit = (actual > line).astype(float)
    pred = np.array([p_over(curves, p, l) for p, l in zip(proj, line)])
    soft, tough = factor >= np.quantile(factor, 0.8), factor <= np.quantile(factor, 0.2)
    return dict(soft_hit=float(hit[soft].mean()), soft_pred=float(pred[soft].mean()), tough_hit=float(hit[tough].mean()),
                tough_pred=float(pred[tough].mean()), all_hit=float(hit.mean()), n_each=int(soft.sum()))


def ridge_ratings(home, away, hs, as_, weights, lam=8.0):
    """Team offense and defense ratings from scores, adjusted for opponents. Returns dict."""
    teams = sorted(set(home) | set(away)); ix = {t: i for i, t in enumerate(teams)}; n = len(teams)
    rows, y, w = [], [], []
    for h, a, s1, s2, wt in zip(home, away, hs, as_, weights):
        r = np.zeros(2 * n + 2); r[ix[h]] = 1; r[n + ix[a]] = -1; r[2 * n] = 1; r[2 * n + 1] = 1; rows.append(r); y.append(s1); w.append(wt)
        r = np.zeros(2 * n + 2); r[ix[a]] = 1; r[n + ix[h]] = -1; r[2 * n] = 1; rows.append(r); y.append(s2); w.append(wt)
    X = np.array(rows); y = np.array(y, float); w = np.sqrt(np.array(w, float))
    reg = np.sqrt(lam) * np.eye(2 * n + 2); reg[2 * n:, :] = 0
    A = np.vstack([X * w[:, None], reg]); b = np.concatenate([y * w, np.zeros(2 * n + 2)])
    beta = np.linalg.lstsq(A, b, rcond=None)[0]
    return {"teams": teams, "off": dict(zip(teams, beta[:n])), "def": dict(zip(teams, beta[n:2 * n])), "mu": beta[2 * n], "hfa": beta[2 * n + 1]}


def predict_game(r, home, away):
    if home not in r["off"] or away not in r["off"]:
        return None
    hp = r["mu"] + r["hfa"] + r["off"][home] - r["def"][away]
    ap = r["mu"] + r["off"][away] - r["def"][home]
    return float(hp), float(ap)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)


def clean(o):
    """Make numpy/pandas values JSON-safe."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is pd.NaT or (isinstance(o, float) and np.isnan(o)):
        return None
    return o
