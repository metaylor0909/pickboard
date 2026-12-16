"""NBA: player projections from minutes, per-minute production and opponent-adjusted defense vs position."""
import json
import math
import re
import numpy as np
import pandas as pd
from common import pid, fit_terms, apply_terms, fetch, pick_bets, norm_name, ew_prior, ew_sum_prior, ratio_curves, count_curve, matchup_check, calibration, ridge_ratings, predict_game, clean

REL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
NAME_FIX = {"LA Clippers": "Los Angeles Clippers"}
STATS = {
    "points": dict(col="points", floor=6, label="points", market="player_points"),
    "rebounds": dict(col="rebounds", floor=2.5, label="rebounds", market="player_rebounds", count=True),
    "assists": dict(col="assists", floor=1.5, label="assists", market="player_assists", count=True),
    "threes": dict(col="three_point_field_goals_made", floor=0.8, label="threes made", market="player_threes", count=True),
    "pra": dict(col="pra", floor=10, label="points + rebounds + assists", market="player_points_rebounds_assists"),
}
HL_MIN, HL_RATE, K_MIN, DEF_N0, MIN_FLOOR = 4.0, 12.0, 80.0, 8.0, 18.0
FLOORS_BET = {"points": 10, "rebounds": 4, "assists": 3, "threes": 1.5, "pra": 16}
MIN_OPP_GAMES = 10
SD_MARGIN, SD_TOTAL = 12.5, 18.0
# game script: margins past 20 are rare enough that a few would set the term for everyone else,
# and a game is only decided -- starters pulled, bench minutes up -- some way past a close one
SCRIPT_CLIP, BLOWOUT_AT = 20.0, 6.0


def pos_group(p):
    p = str(p or "")
    return "C" if p.startswith("C") else ("G" if "G" in p else "F")


def load(seasons):
    frames = [pd.read_parquet(fetch(f"{REL}/espn_nba_player_boxscores/player_box_{s}.parquet", f"nba_box_{s}.parquet", 6)) for s in seasons]
    df = pd.concat(frames, ignore_index=True)
    df = df[(df.season_type == 2) & (~df.did_not_play.fillna(False).astype(bool)) & (df.minutes.fillna(0) > 0)].copy()
    df = df[~df.team_abbreviation.isna() & (df.team_display_name.astype(str).str.len() > 3)]
    for c in ["points", "rebounds", "assists", "three_point_field_goals_made", "minutes"]:
        df[c] = df[c].fillna(0.0).astype(float)
    df["pra"] = df.points + df.rebounds + df.assists
    df["pos"] = df.athlete_position_abbreviation.map(pos_group)
    df["team"] = df.team_abbreviation; df["opp"] = df.opponent_team_abbreviation
    df["date"] = pd.to_datetime(df.game_date)
    df["player_id"] = df.athlete_id
    return df.sort_values(["player_id", "date"]).reset_index(drop=True)


ESPN_INJ = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"


def injuries():
    """Who is hurt, from ESPN's public injury report: {normalised name: {status, detail}}."""
    out = {}
    try:
        with open(fetch(ESPN_INJ, "nba_injuries.json", 1)) as f:
            doc = json.load(f)
    except Exception as e:
        print("nba injuries unavailable:", e)
        return out
    for team in doc.get("injuries") or []:
        for item in team.get("injuries") or []:
            ath = item.get("athlete") or {}
            nm = norm_name(ath.get("displayName") or "")
            status = (item.get("status") or "").strip()
            if not nm or not status:
                continue
            det = ((item.get("details") or {}).get("type") or "").strip()
            out[nm] = {"status": status, "detail": det}
    return out


def schedule(season):
    s = pd.read_parquet(fetch(f"{REL}/espn_nba_schedules/nba_schedule_{season}.parquet", f"nba_sched_{season}.parquet", 3))
    return s[s.season_type == 2].copy()


def add_baselines(df):
    g = df.groupby("player_id", sort=False)
    df["n_prior"] = g.cumcount()
    df["min_proj"] = ew_prior(g["minutes"], HL_MIN)
    den = ew_sum_prior(g["minutes"], HL_RATE).fillna(0)
    for name, s in STATS.items():
        prior = df.groupby("pos").apply(lambda x: x[s["col"]].sum() / x.minutes.sum(), include_groups=False)
        num = ew_sum_prior(g[s["col"]], HL_RATE).fillna(0)
        df[f"{name}_base"] = df.min_proj * (num + df.pos.map(prior) * K_MIN) / (den + K_MIN)
    return df


def defense_factors(d):
    """d: this season's games before the date being projected. Returns {(team, pos, stat): (factor, games)}."""
    out = {}
    if d.empty:
        return out
    for name, s in STATS.items():
        tp = d.groupby(["game_id", "team", "opp", "pos"], as_index=False)[s["col"]].sum().rename(columns={s["col"]: "x"})
        off = tp.groupby(["team", "pos"]).x.agg(["sum", "count"]).rename(columns={"sum": "osum", "count": "on"})
        tp = tp.join(off, on=["team", "pos"])
        tp = tp[tp.on >= 4]
        tp["exp"] = (tp.osum - tp.x) / (tp.on - 1)
        tp = tp[tp.exp > 0]
        tp["ratio"] = (tp.x / tp.exp).clip(0.3, 2.5)
        agg = tp.groupby(["opp", "pos"]).ratio.agg(["sum", "count"])
        for (team, pos), r in agg.iterrows():
            out[(team, pos, name)] = ((r["sum"] + DEF_N0) / (r["count"] + DEF_N0), int(r["count"]))
    return out


OWN_SHARE_MID = 0.15          # a rotation player's typical share of his team's scoring


def expected_margins(season, step_days=7):
    """How far each team was expected to win or lose by, before the game: {(game_id, team): margin}.

    Fitted the same way the slate is -- ridge ratings on games played BEFORE the date in question,
    with last season carried at a lower weight -- so the number is a genuine pre-game estimate and
    carries nothing about the result. Keyed on game_id rather than date and team: the schedule
    stores a UTC tip time, so an evening game falls on the next calendar day there while the box
    score files date it locally."""
    cur, prev = schedule(season), schedule(season - 1)
    done = cur[cur.status_type_completed].copy()
    if done.empty:
        return {}
    done["d"] = pd.to_datetime(done.date).dt.date
    pv = prev[prev.status_type_completed]
    out, r, last = {}, None, None
    for d in sorted(done.d.unique()):
        if last is None or (d - last).days >= step_days:
            past = done[done.d < d]
            tr = pd.concat([pv.assign(w=0.3), past.assign(w=1.0)]) if len(pv) else past.assign(w=1.0)
            if len(tr):
                r = ridge_ratings(tr.home_display_name, tr.away_display_name, tr.home_score, tr.away_score, tr.w, lam=6.0)
                last = d
        if r is None:
            continue
        for row in done[done.d == d].itertuples():
            pred = predict_game(r, row.home_display_name, row.away_display_name)
            if pred:
                out[(int(row.game_id), row.home_abbreviation)] = pred[0] - pred[1]
                out[(int(row.game_id), row.away_abbreviation)] = pred[1] - pred[0]
    return out


def add_script(df, seasons):
    """Attach each team's pre-game expected margin, positive when favoured."""
    look = {}
    for season in seasons:
        try:
            look.update(expected_margins(int(season)))
        except Exception as e:
            print(f"expected margins unavailable for {season}:", e)
    df["exp_margin"] = [look.get((int(g), t), 0.0) for g, t in zip(df.game_id, df.team)]
    return df


def script_terms(exp_margin, name):
    """The two halves of game script, as a projection multiplier.

    `script` is how far the team is favoured. It comes out positive on every stat and on every
    held-out season: a side expected to win produces a little more than its own form suggests, on
    top of what the defence-versus-position factor already says about the opponent.

    `blow` is how far past a close game the margin sits, which is where minutes actually go
    missing -- rotation players run about 3% under their minutes baseline once a game is expected
    to be decided by twelve or more, and roughly on it below that. It is applied only to the stats
    it held up on. On held-out seasons it improved points and points+rebounds+assists on every
    split tried, while on rebounds, assists and threes the coefficient changed sign between
    seasons, which is noise rather than a blowout effect."""
    m = float(np.clip(exp_margin if exp_margin == exp_margin else 0.0, -SCRIPT_CLIP, SCRIPT_CLIP))
    t = {"script": m / 10.0}
    if name in BLOWOUT_STATS:
        t["blow"] = max(abs(m) - BLOWOUT_AT, 0.0) / 10.0
    return t


def add_context(df):
    """Days of rest before each game, and how fast the opponent's games have been running."""
    g = df[["season", "team", "opp", "date"]].drop_duplicates().sort_values(["season", "team", "date"])
    g["rest"] = g.groupby(["season", "team"]).date.diff().dt.days
    rest = {(r.season, r.team, r.date): r.rest for r in g.itertuples()}
    df["b2b"] = [1.0 if rest.get((s, t, d)) == 1 else 0.0 for s, t, d in zip(df.season, df.team, df.date)]
    # pace: the opponent's average game total before this date, against the league average
    tp = df.groupby(["season", "game_id", "team", "date"], as_index=False).points.sum()
    tot = tp.groupby(["season", "game_id"]).points.transform("sum")
    tp["game_total"] = tot
    tp = tp.sort_values("date")
    tp["prior"] = tp.groupby(["season", "team"]).game_total.transform(lambda x: x.shift().expanding().mean())
    league = tp.groupby("season").game_total.transform("mean")
    tp["pace"] = (tp["prior"] / league).fillna(1.0)
    look = {(r.season, r.team, r.date): r.pace for r in tp.itertuples()}
    df["opp_pace"] = [float(look.get((s, o, d), 1.0)) for s, o, d in zip(df.season, df.opp, df.date)]
    df["opp_pace"] = df.opp_pace.clip(0.9, 1.1).fillna(1.0)
    return df


def add_absence(df):
    """For each player-game: how much of the team's usual rotation was missing, both as a share of
    240 minutes and as the points those missing players normally score. Earlier games only."""
    share = pd.Series(0.0, index=df.index)
    pts = pd.Series(0.0, index=df.index)
    own = {k: pd.Series(float("nan"), index=df.index) for k in STATS}
    for (_, _), g in df.groupby(["season", "team"], sort=False):
        g = g.sort_values("date")
        dates = list(dict.fromkeys(g.date.tolist()))
        for i, d in enumerate(dates):
            if i < 3:
                continue
            window = g[(g.date < d) & (g.date >= dates[max(0, i - 4)])]
            rot = window[window.min_proj >= MIN_FLOOR].groupby("player_id")
            mins = rot.min_proj.last()
            scoring = rot.points_base.last()
            today = g[g.date == d]
            gone = ~mins.index.isin(set(today.player_id))
            share.loc[today.index] = float(mins[gone].sum()) / 240.0
            pts.loc[today.index] = float(scoring[gone].sum())
            for st_name in STATS:
                tot = float(rot[f"{st_name}_base"].last().sum())
                if tot > 0:
                    own[st_name].loc[today.index] = (today[f"{st_name}_base"] / tot).clip(0, 0.45).values
    return share.clip(0, 0.5), pts.clip(0, 80), {k: v.fillna(OWN_SHARE_MID) for k, v in own.items()}


def add_matchup(df, seasons, step_days=3):
    for name in STATS:
        df[f"{name}_def"] = 1.0
    for season in seasons:
        cur = df[df.season == season]
        dates = sorted(cur.date.unique())
        if len(dates) < 12:
            continue
        fac, last_calc = {}, None
        for d in dates[10:]:
            if last_calc is None or (d - last_calc).days >= step_days:   # refresh factors every few days
                fac = defense_factors(cur[cur.date < d]); last_calc = d
            m = (df.season == season) & (df.date == d)
            for name in STATS:
                df.loc[m, f"{name}_def"] = [fac.get((o, p, name), (1.0, 0))[0] for o, p in zip(df.loc[m, "opp"], df.loc[m, "pos"])]
    return df


def fit_scale(base, f, actual, absent=None):
    """Least squares for actual = base * (a + w*(matchup - 1) + b*absent_share).
    a corrects overall bias, w is the matchup weight, b is the lift when the rotation is short."""
    cols = [base, base * (f - 1)]
    if absent is not None:
        cols.append(base * absent)
    coef = np.linalg.lstsq(np.column_stack(cols), actual, rcond=None)[0]
    a, w = coef[0], coef[1]
    b = coef[2] if absent is not None else 0.0
    return (round(float(a), 3), round(float(min(max(w, 0.0), 1.5)), 3),
            round(float(min(max(b, 0.0), 2.0)), 3))


def eligible(df, name):
    return df[(df.n_prior >= 5) & (df.min_proj >= MIN_FLOOR) & (df[f"{name}_base"] >= STATS[name]["floor"])]


# Scaling the absence lift by how big the player's own role already is only earns its place on the
# stats that actually redistribute: when a teammate sits, scoring and ball-handling shift toward the
# busiest players, while rebounds go to whoever is on the floor and threes follow role type rather
# than role size. On held-out seasons the term improved points, assists and PRA and made rebounds and
# threes worse, so it is applied to the first three only.
ROLE_STATS = ("points", "assists", "pra")
# the stats a decided game was shown to move; see script_terms
BLOWOUT_STATS = ("points", "pra")


def terms_of(d, name):
    """The adjustments a projection carries, beyond the player's own baseline."""
    m = d["exp_margin"].fillna(0.0).clip(-SCRIPT_CLIP, SCRIPT_CLIP)
    t = {"w": (d[f"{name}_def"] - 1).values,
         "b": d["absent_share"].values,
         "b2b": d["b2b"].values,
         "pace": (d["opp_pace"] - 1).values,
         "script": (m / 10.0).values}
    if name in BLOWOUT_STATS:
        t["blow"] = ((m.abs() - BLOWOUT_AT).clip(lower=0) / 10.0).values
    if name in ROLE_STATS:
        t["c"] = (d["absent_share"] * (d[f"{name}_own"] - OWN_SHARE_MID)).values
    return t


CLAMPS = dict(w=(0.0, 1.5), b=(0.0, 2.0), c=(-6.0, 6.0), b2b=(-0.3, 0.1), pace=(-2.0, 4.0),
              script=(-0.6, 0.6), blow=(-0.6, 0.6))


def fit(df, train, test):
    weights, curves, report = {}, {}, {}
    for name, s in STATS.items():
        e = eligible(df, name)
        tr, te = e[e.season.isin(train)], e[e.season.isin(test)]
        W = fit_terms(tr[f"{name}_base"].values, tr[s["col"]].values, terms_of(tr, name),
                      clamp=CLAMPS)
        weights[name] = W
        a, w, b = W["a"], W["w"], W["b"]
        ptr = pd.Series(apply_terms(tr[f"{name}_base"].values, W, terms_of(tr, name)), index=tr.index)
        curves[name] = count_curve(ptr, tr[s["col"]]) if s.get("count") else ratio_curves(ptr, tr[s["col"]])
        if te.empty:
            continue
        proj = pd.Series(apply_terms(te[f"{name}_base"].values, W, terms_of(te, name)), index=te.index)
        base_only = {k: v for k, v in W.items() if k in ("a", "w")}
        proj_noabs = pd.Series(apply_terms(te[f"{name}_base"].values, base_only,
                                           {"w": (te[f"{name}_def"] - 1).values}), index=te.index)
        # a real ablation: refit the other terms with game script removed, so the comparison says
        # whether the term earns its place rather than what happens if its coefficient is deleted
        drop = lambda d: {k: v for k, v in terms_of(d, name).items() if k not in ("script", "blow")}
        W_ns = fit_terms(tr[f"{name}_base"].values, tr[s["col"]].values, drop(tr), clamp=CLAMPS)
        proj_noscript = pd.Series(apply_terms(te[f"{name}_base"].values, W_ns, drop(te)), index=te.index)
        savg = te.groupby(["player_id", "season"])[s["col"]].transform(lambda x: x.shift().expanding().mean())
        ok = savg.notna()
        rel = te[s["col"]] / te[f"{name}_base"]
        soft, tough = te[f"{name}_def"] >= te[f"{name}_def"].quantile(0.8), te[f"{name}_def"] <= te[f"{name}_def"].quantile(0.2)
        med = te.groupby("player_id")[s["col"]].transform("median")
        cal = calibration(curves[name], proj.values, te[s["col"]].values)
        mc = matchup_check(curves[name], (te[f"{name}_base"] * a).values, proj.values, te[f"{name}_def"].values, te[s["col"]].values)
        short_team = te["absent_share"] >= 0.12
        mg = te["exp_margin"].fillna(0.0)
        rel_all = te[s["col"]] / te[f"{name}_base"]
        decided, close = mg.abs() >= 12, mg.abs() < 4
        report[name] = dict(label=s["label"], n=int(len(te)), weight=w, scale=a, absence=b, terms=W,
                            script=W.get("script", 0.0), blowout=W.get("blow", 0.0),
                            mae_no_script=float((te[s["col"]] - proj_noscript).abs().mean()),
                            game_script=dict(n_decided=int(decided.sum()), n_close=int(close.sum()),
                                             decided_vs_base=float(rel_all[decided].mean()) if decided.sum() else None,
                                             close_vs_base=float(rel_all[close].mean()) if close.sum() else None,
                                             decided_minutes_vs_base=float((te.minutes[decided] / te.min_proj[decided]).mean()) if decided.sum() else None,
                                             close_minutes_vs_base=float((te.minutes[close] / te.min_proj[close]).mean()) if close.sum() else None),
                            mae_no_absence=float((te[s["col"]] - proj_noabs).abs().mean()),
                            short_rotation=dict(n=int(short_team.sum()),
                                                actual_vs_base=float((te[s["col"]][short_team] / te[f"{name}_base"][short_team]).mean()),
                                                full_vs_base=float((te[s["col"]][~short_team] / te[f"{name}_base"][~short_team]).mean())),
                            mae_model=float((te[s["col"]] - proj).abs().mean()), mae_no_matchup=float((te[s["col"]] - te[f"{name}_base"]).abs().mean()),
                            mae_season_avg=float((te[s["col"]][ok] - savg[ok]).abs().mean()),
                            soft_vs_base=float(rel[soft].mean()), tough_vs_base=float(rel[tough].mean()),
                            soft_over_median=float((te[s["col"]][soft] > med[soft]).mean()), tough_over_median=float((te[s["col"]][tough] > med[tough]).mean()),
                            matchup=mc,
                            calibration=[dict(predicted=float(r.predicted), actual=float(r.actual), n=int(r.n)) for r in cal.itertuples()])
    return weights, curves, report


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def game_backtest(sched_prev, sched_cur, team_share=None):
    """Walk-forward team ratings, and how much a short rotation actually costs a team in points."""
    done = sched_cur[sched_cur.status_type_completed].sort_values("date")
    dates = sorted(pd.to_datetime(done.date).dt.date.unique())
    res = []
    for d in dates[25::7]:                      # refit weekly once a month of games exists
        past = done[pd.to_datetime(done.date).dt.date < d]
        week = done[(pd.to_datetime(done.date).dt.date >= d) & (pd.to_datetime(done.date).dt.date < d + pd.Timedelta(days=7))]
        tr = pd.concat([sched_prev[sched_prev.status_type_completed].assign(w=0.3), past.assign(w=1.0)])
        r = ridge_ratings(tr.home_display_name, tr.away_display_name, tr.home_score, tr.away_score, tr.w, lam=6.0)
        for row in week.itertuples():
            p = predict_game(r, row.home_display_name, row.away_display_name)
            if not p:
                continue
            day = pd.Timestamp(row.date).date()
            sh = (team_share or {})
            res.append(dict(m=p[0] - p[1], t=p[0] + p[1], am=row.home_score - row.away_score, tt=row.home_score + row.away_score,
                            hp=p[0], ap=p[1], hs=row.home_score, as_=row.away_score,
                            h_sh=float(sh.get((day, row.home_abbreviation), (0.0, 0.0))[1]), a_sh=float(sh.get((day, row.away_abbreviation), (0.0, 0.0))[1])))
    d = pd.DataFrame(res)
    out = dict(games=int(len(d)), winner_hit=float((np.sign(d.m) == np.sign(d.am)).mean()),
               mae_margin=float((d.m - d.am).abs().mean()), mae_total=float((d.t - d.tt).abs().mean()))
    # points a team actually loses per unit of missing rotation, from both sides of every game
    sh = np.concatenate([d.h_sh.values, d.a_sh.values])
    resid = np.concatenate([(d.hs - d.hp).values, (d.as_ - d.ap).values])
    ok = np.isfinite(sh) & np.isfinite(resid)
    cost = 0.0
    if ok.sum() > 100 and sh[ok].std() > 1e-6:
        cost = float(np.linalg.lstsq(sh[ok].reshape(-1, 1), resid[ok], rcond=None)[0][0])
    cost = round(min(max(cost, -1.0), 0.0), 3)       # points kept per point of scoring removed
    thin = sh > 12.0
    out["absence_cost_per_share"] = cost
    out["absence_check"] = dict(n=int(thin.sum()), short_resid=float(resid[thin].mean()) if thin.sum() else None,
                                full_resid=float(resid[~thin].mean()))
    return out


def team_share_lookup(df, season):
    """{(date, team abbr): (share of rotation missing, points of scoring missing)}."""
    cur = df[df.season == season]
    g = cur.groupby([cur.date.dt.date, "team"])[["absent_share", "absent_points"]].first()
    return {k: (float(v.absent_share), float(v.absent_points)) for k, v in g.iterrows()}


def build_slate(df, sched, sched_prev, weights, curves, season, horizon_days=4, now=None, absence_cost=0.0, prop_lines=None, calib=None):
    now = now or pd.Timestamp.now(tz="UTC")
    sched = sched.copy(); sched["tip"] = pd.to_datetime(sched.date, utc=True)
    done = sched[sched.status_type_completed]
    up = sched[(~sched.status_type_completed) & (sched.tip > now - pd.Timedelta(hours=4)) & (sched.tip < now + pd.Timedelta(days=horizon_days))].sort_values("tip")
    tr = pd.concat([sched_prev[sched_prev.status_type_completed].assign(w=0.3), done.assign(w=1.0)])
    ratings = ridge_ratings(tr.home_display_name, tr.away_display_name, tr.home_score, tr.away_score, tr.w, lam=6.0)

    cur = df[df.season == season]
    fac = defense_factors(cur)
    # pace and rest for games still to come
    tp = cur.groupby(["game_id", "team", "date"], as_index=False).points.sum()
    tot = tp.groupby("game_id").points.transform("sum")
    tp["game_total"] = tot
    league_tot = float(tp.game_total.mean()) or 1.0
    team_pace = {t: min(max(float(v) / league_tot, 0.9), 1.1) for t, v in tp.groupby("team").game_total.mean().items()}
    # each player's share of his team's rotation baseline, per stat

    ranks = {}
    for name in STATS:
        for pos in "GFC":
            xs = sorted([(v[0], k[0]) for k, v in fac.items() if k[1] == pos and k[2] == name])
            for i, (_, team) in enumerate(xs):
                ranks[(team, pos, name)] = i + 1
    g = df.groupby("player_id", sort=False)
    mins = g["minutes"].transform(lambda x: x.ewm(halflife=HL_MIN, min_periods=1).mean())
    den = g["minutes"].transform(lambda x: x.ewm(halflife=HL_RATE, min_periods=1).sum())
    now_cols = {"min_now": mins}
    for name, s in STATS.items():
        prior = df.groupby("pos").apply(lambda x: x[s["col"]].sum() / x.minutes.sum(), include_groups=False)
        num = g[s["col"]].transform(lambda x: x.ewm(halflife=HL_RATE, min_periods=1).sum())
        now_cols[f"{name}_now"] = mins * (num + df.pos.map(prior) * K_MIN) / (den + K_MIN)
    last = df.assign(**now_cols).groupby("player_id").tail(1)
    last = last[last.season == season]
    team_dates = cur.groupby("team").date.apply(lambda x: sorted(x.unique()))
    counts = cur.groupby("player_id").size()
    inj = injuries()
    OUT_RE = re.compile(r"\bout\b|doubtful", re.I)

    out, team_out, seen_all, own_share = [], {}, [], {}
    for row in up.itertuples():
        team_out = {}
        home, away = row.home_display_name, row.away_display_name
        pg = predict_game(ratings, home, away)
        model = None
        # how far each side is expected to win or lose by, for the game-script term. This model's
        # own margin, which is the same kind of number the term was fitted on -- the books' spread
        # is sharper but sits on a different scale, so mixing the two would misread the coefficient.
        gmargin = (pg[0] - pg[1]) if pg else 0.0
        exp_margin = {row.home_abbreviation: gmargin, row.away_abbreviation: -gmargin}
        players = []
        for team, opp in ((row.away_abbreviation, row.home_abbreviation), (row.home_abbreviation, row.away_abbreviation)):
            td = team_dates.get(team, [])
            if not td:
                continue
            recent_cut = td[-3] if len(td) >= 3 else td[0]
            cand = last[(last.team == team) & (last.date >= recent_cut) & (last.min_now >= MIN_FLOOR)]
            # minutes missing from the usual rotation, the same measure the model was fitted on
            sidelined = [(p.athlete_display_name, float(p.min_now)) for p in cand.itertuples()
                         if OUT_RE.search((inj.get(norm_name(p.athlete_display_name)) or {}).get("status", "") or "")]
            absent_share = min(sum(m for _, m in sidelined) / 240.0, 0.5)
            td_all = team_dates.get(team, [])
            b2b = 1.0 if (len(td_all) and (row.tip.tz_convert("UTC").normalize() - pd.Timestamp(td_all[-1]).tz_localize("UTC").normalize()).days <= 1) else 0.0
            for nm in STATS:
                tot_base = float(sum(getattr(p, f"{nm}_now", 0.0) or 0.0 for p in cand.itertuples()))
                if tot_base > 0:
                    own_share[(team, nm)] = {p.player_id: min(max(float(getattr(p, f"{nm}_now", 0.0) or 0.0) / tot_base, 0.0), 0.45)
                                             for p in cand.itertuples()}
            for p in cand.itertuples():
                if counts.get(p.player_id, 0) < 5:
                    continue
                stats = {}
                hist_df = cur[cur.player_id == p.player_id].sort_values("date")
                for name, s in STATS.items():
                    base = getattr(p, f"{name}_now")
                    if not (base >= s["floor"]):
                        continue
                    f, n = fac.get((opp, p.pos, name), (1.0, 0))
                    hist = hist_df[s["col"]].tolist()
                    W = weights[name]
                    mine = OUT_RE.search((inj.get(norm_name(p.athlete_display_name)) or {}).get("status", "") or "")
                    share = 0.0 if mine else absent_share      # a player who is out gets no lift from others being out
                    own = own_share.get((team, name), {}).get(p.player_id, OWN_SHARE_MID)
                    sc = script_terms(exp_margin.get(team, 0.0), name)
                    terms = dict({"w": f - 1, "b": share, "c": share * (own - OWN_SHARE_MID),
                                  "b2b": b2b, "pace": team_pace.get(opp, 1.0) - 1.0}, **sc)
                    proj = base * (W["a"] + sum(W.get(k, 0.0) * v for k, v in terms.items()))
                    stats[name] = dict(proj=proj,
                                       base=base, opp_factor=f, absent_share=share, absent_lift=W.get("b", 0.0) * share,
                                       pace=team_pace.get(opp, 1.0), b2b=bool(b2b),
                                       exp_margin=round(exp_margin.get(team, 0.0), 1),
                                       script_lift=sum(W.get(k, 0.0) * v for k, v in sc.items()),
                                       opp_rank=ranks.get((opp, p.pos, name)), opp_games=n, last5=hist[-5:], avg=float(np.mean(hist)), median=float(np.median(hist)))
                if stats:
                    hurt = inj.get(norm_name(p.athlete_display_name))
                    status = hurt["status"] if hurt else (None if p.date >= td[-1] else "Missed last game")
                    players.append(dict(id=pid(p.player_id), name=p.athlete_display_name, pos=p.pos, team=team, opp=opp, minutes=float(p.min_now),
                                        status=status, status_detail=(hurt or {}).get("detail") or None, stats=stats))
            lost = sum(float(p.points_now) for p in cand.itertuples()
                       if OUT_RE.search((inj.get(norm_name(p.athlete_display_name)) or {}).get("status", "") or ""))
            team_out[team] = dict(share=absent_share, points_out=round(lost, 1),
                                  players=[n for n, _ in sorted(sidelined, key=lambda x: -x[1])])
        gkey = (norm_name(NAME_FIX.get(away, away)), norm_name(NAME_FIX.get(home, home)))
        bets_here, far_here, seen_here = pick_bets(players, {k: dict(label=v["label"], market=v["market"]) for k, v in STATS.items()},
                                        weights, curves, FLOORS_BET, MIN_OPP_GAMES, (prop_lines or {}).get(gkey), calib=calib)
        seen_all += seen_here
        if pg:
            hs = team_out.get(row.home_abbreviation, {}).get("points_out", 0.0)
            as_ = team_out.get(row.away_abbreviation, {}).get("points_out", 0.0)
            hp, ap = pg[0] + absence_cost * hs, pg[1] + absence_cost * as_
            model = dict(home_pts=hp, away_pts=ap, margin=hp - ap, total=hp + ap, p_home=norm_cdf((hp - ap) / SD_MARGIN),
                         home_pts_healthy=pg[0], away_pts_healthy=pg[1], absence_points=dict(home=absence_cost * hs, away=absence_cost * as_))
        out.append(dict(id=str(row.game_id), time=row.tip.strftime("%Y-%m-%dT%H:%M:%SZ"), away=NAME_FIX.get(away, away), home=NAME_FIX.get(home, home),
                        away_abbr=row.away_abbreviation, home_abbr=row.home_abbreviation, line=None, model=model, players=players,
                        bets=bets_here, far_from_market=far_here,
                        sidelined=team_out))
    defense = [dict(team=k[0], pos=k[1], stat=k[2], factor=v[0], games=v[1], rank=ranks.get(k)) for k, v in fac.items()]
    return out, defense, len(inj), seen_all


def run(season, prop_lines=None, calib=None):
    seasons = [season - 3, season - 2, season - 1, season]
    df = add_baselines(load(seasons))
    df = add_script(df, seasons)
    df["absent_share"], df["absent_points"], _own = add_absence(df)
    for _k, _v in _own.items():
        df[f"{_k}_own"] = _v
    df = add_context(df)
    df = add_matchup(df, seasons)
    weights, curves, report = fit(df, [season - 2], [season - 1])
    weights_live, curves_live, _ = fit(df, [season - 2, season - 1], [])
    sched, sched_prev, sched_pp = schedule(season), schedule(season - 1), schedule(season - 2)
    gm = game_backtest(sched_pp, sched_prev, team_share_lookup(df, season - 1))
    slate, defense, n_inj, seen = build_slate(df, sched, sched_prev, weights_live, curves_live, season, absence_cost=gm["absence_cost_per_share"], prop_lines=prop_lines, calib=calib)
    meta = {k: dict(label=v["label"], market=v["market"], integer=True) for k, v in STATS.items()}
    doc = clean(dict(sport="nba", season=season, stats=meta, weights=weights_live, curves=curves_live, games=slate, defense=defense,
                      backtest=dict(props=report, test_season=season - 1, train_season=season - 2, games=gm),
                      injury_report=n_inj > 0, calibration=calib or {}, through_date=str(df[df.season == season].date.max().date())))
    return df, doc, seen


if __name__ == "__main__":
    import json, sys
    _, out, _seen = run(int(sys.argv[1]) if len(sys.argv) > 1 else 2027)
    for k, v in out["backtest"]["props"].items():
        sr = v["short_rotation"]
        print(f"{k:9s} n={v['n']:6d} a={v['scale']} w={v['weight']} b={v['absence']}  MAE model {v['mae_model']:.3f} | no absence {v['mae_no_absence']:.3f} | no matchup {v['mae_no_matchup']:.3f} | season avg {v['mae_season_avg']:.3f}")
        print(f"          short rotation (n={sr['n']}): actual/base {sr['actual_vs_base']:.3f} vs full-strength {sr['full_vs_base']:.3f}")
        print("          calib:", " ".join(f"{c['predicted']:.2f}->{c['actual']:.2f}({c['n']})" for c in v["calibration"]))
    print("games:", json.dumps(out["backtest"]["games"]))
    print("slate:", len(out["games"]), "games;", sum(len(x["players"]) for x in out["games"]), "players; weights", out["weights"], "through", out["through_date"])
    for gm in out["games"][:3]:
        print(gm["time"], gm["away"], "@", gm["home"], {k: round(v, 1) for k, v in gm["model"].items()}, len(gm["players"]))
