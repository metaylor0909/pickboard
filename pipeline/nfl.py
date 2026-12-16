"""NFL: player projections from usage, efficiency and opponent-adjusted defense vs position."""
import math
import numpy as np
import pandas as pd
from common import fetch, norm_name, pick_bets, fit_terms, apply_terms, ew_prior, ew_sum_prior, ratio_curves, count_curve, matchup_check, p_over, calibration, ridge_ratings, predict_game, clean

REL = "https://github.com/nflverse/nflverse-data/releases/download"
TEAMS = {"ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens", "BUF": "Buffalo Bills", "CAR": "Carolina Panthers",
         "CHI": "Chicago Bears", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys", "DEN": "Denver Broncos",
         "DET": "Detroit Lions", "GB": "Green Bay Packers", "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
         "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers", "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins",
         "MIN": "Minnesota Vikings", "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants", "NYJ": "New York Jets",
         "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers", "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers",
         "TB": "Tampa Bay Buccaneers", "TEN": "Tennessee Titans", "WAS": "Washington Commanders"}
# stat -> volume column, value column, positions, smallest projection worth showing, The Odds API market key
STATS = {
    "pass_yds": dict(vol="attempts", val="passing_yards", pos=["QB"], floor=120, label="passing yards", market="player_pass_yds", k=60),
    "rush_yds": dict(vol="carries", val="rushing_yards", pos=["RB", "QB"], floor=18, label="rushing yards", market="player_rush_yds", k=25),
    "rec_yds": dict(vol="targets", val="receiving_yards", pos=["WR", "TE", "RB"], floor=15, label="receiving yards", market="player_reception_yds", k=20),
    "receptions": dict(vol="targets", val="receptions", pos=["WR", "TE", "RB"], floor=1.8, label="receptions", market="player_receptions", k=20, count=True),
}
HL_VOL, HL_EFF, DEF_N0 = 3.0, 10.0, 5.0
# which pool of team volume a stat competes for, and who is in that pool
POOL = {"pass_yds": "targets", "rush_yds": "carries", "rec_yds": "targets", "receptions": "targets"}
POOL_POS = {"targets": ("WR", "TE", "RB"), "carries": ("RB",)}
OUT_STATUS = ("Out", "Doubtful")
FLOORS_BET = {"pass_yds": 150, "rush_yds": 30, "rec_yds": 25, "receptions": 3}
MIN_OPP_GAMES = 6
SD_MARGIN, SD_TOTAL = 13.3, 13.6
# spreads past two touchdowns are rare, and left unclipped a handful of them would set the
# game-script coefficient for everyone else
SCRIPT_CLIP = 14.0


def load(seasons):
    frames = []
    for s in seasons:
        d = pd.read_csv(fetch(f"{REL}/stats_player/stats_player_week_{s}.csv", f"nfl_stats_{s}.csv", 6), low_memory=False)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.position.isin(["QB", "RB", "WR", "TE"])].copy()
    for c in ["attempts", "carries", "targets", "passing_yards", "rushing_yards", "receiving_yards", "receptions"]:
        df[c] = df[c].fillna(0.0)
    df["t"] = df.season * 100 + df.week + np.where(df.season_type == "POST", 30, 0)
    return df.sort_values(["player_id", "t"]).reset_index(drop=True)


def games():
    return pd.read_csv(fetch(f"{REL}/schedules/games.csv", "nfl_games.csv", 3), low_memory=False)


def add_baselines(df):
    """Each player's projection before the matchup: recent volume x longer-run efficiency."""
    g = df.groupby("player_id", sort=False)
    df["n_prior"] = g.cumcount()
    for name, s in STATS.items():
        prior_eff = df.groupby("position").apply(lambda x: x[s["val"]].sum() / max(x[s["vol"]].sum(), 1), include_groups=False)
        pe = df.position.map(prior_eff)
        vol = ew_prior(g[s["vol"]], HL_VOL)
        num = ew_sum_prior(g[s["val"]], HL_EFF); den = ew_sum_prior(g[s["vol"]], HL_EFF)
        eff = (num.fillna(0) + pe * s["k"]) / (den.fillna(0) + s["k"])
        df[f"{name}_vol"] = vol; df[f"{name}_eff"] = eff; df[f"{name}_base"] = vol * eff
    return df


def script_of(fav_by, position, name):
    """The game-script term: how far this player's team is favoured, in tens of points.

    A favourite protects a lead by running, and a trailing team throws to catch up, so the spread
    belongs in the projection. How much of it survives differs by stat, and the coefficient is
    fitted per stat rather than assumed: on pass and target volume the effect is large but it is
    cancelled in YARDS, because a team that throws less also throws more efficiently (7.6 yards an
    attempt for big favourites against 6.5 for big underdogs). On the ground both halves push the
    same way -- favourites carry more often AND gain more per carry -- so rushing is where the
    spread actually moves a projection.

    Quarterback rushing is zeroed: that yardage comes from scrambles on dropbacks, so the running
    back effect does not transfer, and the direct evidence on quarterbacks is thin and changes sign
    between seasons. Carrying the running back coefficient over to them made the held-out season
    worse, so no quarterback rushing claim is made either way."""
    s = np.clip(np.asarray(fav_by, float), -SCRIPT_CLIP, SCRIPT_CLIP) / 10.0
    if name == "rush_yds":
        s = np.where(np.asarray(position) == "QB", 0.0, s)
    return s


def add_script(df):
    """Attach the points each team was favoured by, from the closing spread on the schedule file.
    A pre-game number, so it carries nothing about how the game turned out."""
    g = games()
    sp = {}
    for r in g.itertuples():
        if pd.isna(r.spread_line):
            continue
        sp[(int(r.season), int(r.week), r.home_team)] = float(r.spread_line)
        sp[(int(r.season), int(r.week), r.away_team)] = -float(r.spread_line)
    df["fav_by"] = [sp.get((s, w, t), 0.0) for s, w, t in zip(df.season, df.week, df.team)]
    return df


def defense_factors(df, season, before_t):
    """How much each defense allows to each position, relative to what those offenses usually produce.
    Uses only games in `season` played before `before_t`. Returns {(team, pos, stat): (factor, games)}."""
    d = df[(df.season == season) & (df.t < before_t)]
    out = {}
    if d.empty:
        return out
    for name, s in STATS.items():
        tp = d.groupby(["t", "team", "opponent_team", "position"], as_index=False)[s["val"]].sum().rename(columns={s["val"]: "x"})
        off = tp.groupby(["team", "position"]).x.agg(["sum", "count"]).rename(columns={"sum": "osum", "count": "on"})
        tp = tp.join(off, on=["team", "position"])
        tp = tp[tp.on >= 3]
        tp["exp"] = (tp.osum - tp.x) / (tp.on - 1)        # that offense's average in its OTHER games
        tp = tp[tp.exp > 0]
        tp["ratio"] = (tp.x / tp.exp).clip(0.25, 2.5)
        agg = tp.groupby(["opponent_team", "position"]).ratio.agg(["sum", "count"])
        for (team, pos), r in agg.iterrows():
            out[(team, pos, name)] = ((r["sum"] + DEF_N0) / (r["count"] + DEF_N0), int(r["count"]))
    return out


def add_matchup(df, seasons):
    """Attach the defense factor each player faced, computed walk-forward."""
    for name in STATS:
        df[f"{name}_def"] = 1.0
    for season in seasons:
        ts = sorted(df[df.season == season].t.unique())
        for t in ts[3:]:
            fac = defense_factors(df, season, t)
            m = (df.t == t)
            if not m.any():
                continue
            for name in STATS:
                df.loc[m, f"{name}_def"] = [fac.get((o, p, name), (1.0, 0))[0] for o, p in zip(df.loc[m, "opponent_team"], df.loc[m, "position"])]
    return df


def fit_scale(base, f, actual, absent=None):
    """Least squares for actual = base * (a + w*(matchup - 1) + b*absent_share).
    b may be negative here: a quarterback loses when his receivers are out."""
    cols = [base, base * (f - 1)]
    if absent is not None:
        cols.append(base * absent)
    coef = np.linalg.lstsq(np.column_stack(cols), actual, rcond=None)[0]
    b = coef[2] if absent is not None else 0.0
    return (round(float(coef[0]), 3), round(float(min(max(coef[1], 0.0), 1.5)), 3),
            round(float(min(max(b, -1.0), 2.0)), 3))


def weekly_out(seasons):
    """Players listed Out or Doubtful, by week: {(season, week, team): {gsis_id}}."""
    out = {}
    for season in seasons:
        try:
            d = pd.read_csv(fetch(f"{REL}/injuries/injuries_{season}.csv", f"nfl_inj_{season}.csv", 3), low_memory=False)
        except Exception as e:
            print(f"injuries {season} unavailable:", e)
            continue
        d = d[d.report_status.isin(OUT_STATUS)]
        for r in d.itertuples():
            out.setdefault((int(r.season), int(r.week), r.team), set()).add(r.gsis_id)
    return out


def pool_denoms(df):
    """League-average team targets and carries per game, a steady denominator for absence shares."""
    out = {}
    for pool, poss in POOL_POS.items():
        tg = df[df.position.isin(poss)].groupby(["t", "team"])[pool].sum()
        out[pool] = max(float(tg.mean()), 1.0)
    return out


def add_absence(df, seasons):
    """For each player-game: the share of his team's usual targets (or carries) that is listed Out.
    Built from the injury report filed that week and from volume in earlier games only."""
    inj = weekly_out(seasons)
    # league-average team volume per game, used as a steady denominator
    denom = pool_denoms(df)
    # every player's last known volume before each game
    hist = {}
    for pool, poss in POOL_POS.items():
        col = {"targets": "rec_yds_vol", "carries": "rush_yds_vol"}[pool]
        sub = df[df.position.isin(poss)].dropna(subset=[col]).sort_values("t")
        for pid, g in sub.groupby("player_id", sort=False):
            hist[(pool, pid)] = (g["t"].to_numpy(), g[col].to_numpy())
    shares = {}
    for (season, week, team), ids in inj.items():
        t = season * 100 + week
        for pool in POOL_POS:
            miss = 0.0
            for pid in ids:
                h = hist.get((pool, pid))
                if not h:
                    continue
                k = np.searchsorted(h[0], t)
                if k > 0:
                    miss += float(h[1][k - 1])
            shares[(season, week, team, pool)] = min(miss / denom[pool], 0.6)
    qb_out = {}
    for (season, week, team), ids in inj.items():
        h = [(hist.get(("targets", pid)), pid) for pid in ids]
        qb_out[(season, week, team)] = 0.0
    # a starting quarterback counts separately: his replacement is another quarterback
    qb_vol = df[df.position == "QB"].sort_values("t")
    qb_hist = {pid: (g["t"].to_numpy(), g["pass_yds_vol"].to_numpy()) for pid, g in qb_vol.groupby("player_id", sort=False)}
    for (season, week, team), ids in inj.items():
        t = season * 100 + week
        best = 0.0
        for pid in ids:
            h = qb_hist.get(pid)
            if not h:
                continue
            k = np.searchsorted(h[0], t)
            if k > 0:
                best = max(best, float(h[1][k - 1]))
        qb_out[(season, week, team)] = 1.0 if best >= 15 else 0.0   # 15+ pass attempts a game = a starter
    df["team_absent"] = [shares.get((sn, wk, tm, "targets"), 0.0) for sn, wk, tm in zip(df.season, df.week, df.team)]
    # days of rest, from the schedule: a short week is under 7
    try:
        g = pd.read_csv(fetch(f"{REL}/schedules/games.csv", "nfl_games.csv", 3), low_memory=False)
        rest = {}
        for r in g.itertuples():
            rest[(int(r.season), int(r.week), r.home_team)] = r.home_rest
            rest[(int(r.season), int(r.week), r.away_team)] = r.away_rest
        df["short_week"] = [1.0 if (rest.get((s, w, t)) or 7) < 7 else 0.0 for s, w, t in zip(df.season, df.week, df.team)]
        df["long_rest"] = [1.0 if (rest.get((s, w, t)) or 7) > 9 else 0.0 for s, w, t in zip(df.season, df.week, df.team)]
    except Exception as e:
        print("rest unavailable:", e)
        df["short_week"] = 0.0
        df["long_rest"] = 0.0
    df["qb_out"] = [qb_out.get((sn, wk, tm), 0.0) for sn, wk, tm in zip(df.season, df.week, df.team)]
    denom_v = denom
    for name, pool in POOL.items():
        col = {"targets": "rec_yds_vol", "carries": "rush_yds_vol"}[pool]
        df[f"{name}_own"] = (df[col].fillna(0.0) / denom_v[pool]).clip(0, 0.6)
        vals = [shares.get((sn, wk, tm, pool), 0.0) for sn, wk, tm in zip(df.season, df.week, df.team)]
        in_pool = df.position.isin(POOL_POS[pool]) | (name == "pass_yds")
        df[f"{name}_absent"] = np.where(in_pool, vals, 0.0)
    return df


OWN_SHARE_MID = {"targets": 0.14, "carries": 0.3}


def terms_of(d, name):
    mid = OWN_SHARE_MID[POOL[name]]
    return {"w": (d[f"{name}_def"] - 1).values,
            "b": d[f"{name}_absent"].values,
            "script": script_of(d["fav_by"].values, d["position"].values, name),
            # Two terms were fitted here and left out on purpose. A role-size interaction ran into its
            # limits on every stat, and short-week/extra-rest terms came out +0.090 on passing but
            # -0.048 on rushing while held-out accuracy moved by hundredths of a yard. A coefficient
            # that flips sign between stats is noise, not a rest effect. The rest days are still
            # carried through to the page as plain information.
            }


def eligible(df, name):
    s = STATS[name]
    return df[(df.position.isin(s["pos"])) & (df.n_prior >= 3) & (df[f"{name}_base"] >= s["floor"]) & (df[s["vol"]] + df[s["val"]] > -1)]


def fit(df, train_seasons, test_seasons):
    """Pick how much weight the matchup deserves on the training seasons, then score it on the test season."""
    report, weights, curves = {}, {}, {}
    for name, s in STATS.items():
        e = eligible(df, name)
        tr, te = e[e.season.isin(train_seasons)], e[e.season.isin(test_seasons)]
        W = fit_terms(tr[f"{name}_base"].values, tr[s["val"]].values, terms_of(tr, name),
                      clamp=dict(w=(0.0, 1.5), b=(-1.0, 2.0), script=(-0.5, 0.5)))
        weights[name] = W
        a, w, b = W["a"], W["w"], W["b"]
        proj_tr = pd.Series(apply_terms(tr[f"{name}_base"].values, W, terms_of(tr, name)), index=tr.index)
        curves[name] = count_curve(proj_tr, tr[s["val"]]) if s.get("count") else ratio_curves(proj_tr, tr[s["val"]])
        proj = pd.Series(apply_terms(te[f"{name}_base"].values, W, terms_of(te, name)), index=te.index)
        proj_noabs = pd.Series(apply_terms(te[f"{name}_base"].values, {"a": W["a"], "w": W["w"]},
                                           {"w": (te[f"{name}_def"] - 1).values}), index=te.index)
        # a real ablation: refit the other terms with game script removed, so the comparison says
        # whether the term earns its place rather than what happens if its coefficient is deleted
        drop = lambda d: {k: v for k, v in terms_of(d, name).items() if k != "script"}
        W_ns = fit_terms(tr[f"{name}_base"].values, tr[s["val"]].values, drop(tr),
                         clamp=dict(w=(0.0, 1.5), b=(-1.0, 2.0)))
        proj_noscript = pd.Series(apply_terms(te[f"{name}_base"].values, W_ns, drop(te)), index=te.index)
        season_avg = te.groupby(["player_id", "season"])[s["val"]].transform(lambda x: x.shift().expanding().mean())
        ok = season_avg.notna()
        rel = te[s["val"]] / te[f"{name}_base"]
        soft, tough = te[f"{name}_def"] >= te[f"{name}_def"].quantile(0.8), te[f"{name}_def"] <= te[f"{name}_def"].quantile(0.2)
        med = te.groupby("player_id")[s["val"]].transform("median")
        cal = calibration(curves[name], proj.values, te[s["val"]].values)
        mc = matchup_check(curves[name], (te[f"{name}_base"] * a).values, proj.values, te[f"{name}_def"].values, te[s["val"]].values)
        thin = te[f"{name}_absent"] >= 0.12
        fav = te.fav_by.clip(-SCRIPT_CLIP, SCRIPT_CLIP)
        big_fav, big_dog = fav >= fav.quantile(0.75), fav <= fav.quantile(0.25)
        rel_all = te[s["val"]] / te[f"{name}_base"]
        report[name] = dict(label=s["label"], n=int(len(te)), weight=w, scale=a, absence=b, terms=W,
                            script=W.get("script", 0.0),
                            mae_no_script=float((te[s["val"]] - proj_noscript).abs().mean()),
                            game_script=dict(n_fav=int(big_fav.sum()), n_dog=int(big_dog.sum()),
                                             favoured_vs_base=float(rel_all[big_fav].mean()) if big_fav.sum() else None,
                                             underdog_vs_base=float(rel_all[big_dog].mean()) if big_dog.sum() else None),
                            mae_no_absence=float((te[s["val"]] - proj_noabs).abs().mean()),
                            short_rotation=dict(n=int(thin.sum()),
                                                actual_vs_base=float((te[s["val"]][thin] / te[f"{name}_base"][thin]).mean()) if thin.sum() else None,
                                                full_vs_base=float((te[s["val"]][~thin] / te[f"{name}_base"][~thin]).mean())),
                            mae_model=float((te[s["val"]] - proj).abs().mean()),
                            mae_no_matchup=float((te[s["val"]] - te[f"{name}_base"]).abs().mean()),
                            mae_season_avg=float((te[s["val"]][ok] - season_avg[ok]).abs().mean()),
                            soft_vs_base=float(rel[soft].mean()), tough_vs_base=float(rel[tough].mean()),
                            soft_over_median=float((te[s["val"]][soft] > med[soft]).mean()), tough_over_median=float((te[s["val"]][tough] > med[tough]).mean()),
                            matchup=mc,
                            calibration=[dict(predicted=float(r.predicted), actual=float(r.actual), n=int(r.n)) for r in cal.itertuples()])
    return weights, curves, report


def game_model_backtest(g, seasons, team_abs=None):
    """Team ratings from scores, tested against the closing spread and total."""
    res = []
    for season in seasons:
        cur = g[(g.season == season) & g.home_score.notna() & (g.game_type == "REG")]
        prev = g[(g.season == season - 1) & g.home_score.notna()]
        for wk in sorted(cur.week.unique()):
            if wk < 5:
                continue
            past = cur[cur.week < wk]
            tr = pd.concat([prev.assign(w=0.35), past.assign(w=1.0)])
            r = ridge_ratings(tr.home_team, tr.away_team, tr.home_score, tr.away_score, tr.w)
            for row in cur[cur.week == wk].itertuples():
                p = predict_game(r, row.home_team, row.away_team)
                if p is None or pd.isna(row.spread_line) or pd.isna(row.total_line):
                    continue
                ta = team_abs or {}
                hk, ak = (season, int(row.week), row.home_team), (season, int(row.week), row.away_team)
                res.append(dict(m=p[0] - p[1], tot=p[0] + p[1], line=row.spread_line, tl=row.total_line,
                                act_m=row.home_score - row.away_score, act_t=row.home_score + row.away_score,
                                hp=p[0], ap=p[1], hs=row.home_score, as_=row.away_score,
                                h_sh=ta.get(hk, (0.0, 0.0))[0], a_sh=ta.get(ak, (0.0, 0.0))[0],
                                h_qb=ta.get(hk, (0.0, 0.0))[1], a_qb=ta.get(ak, (0.0, 0.0))[1]))
    d = pd.DataFrame(res)
    d["side"] = np.sign(d.m - d.line); d["cover"] = np.sign(d.act_m - d.line)
    d["ou"] = np.sign(d.tot - d.tl); d["ou_res"] = np.sign(d.act_t - d.tl)
    def rec(mask, a, b):
        x = d[mask & (d[b] != 0)]
        return dict(n=int(len(x)), hit=float((x[a] == x[b]).mean()) if len(x) else None)
    sh = np.concatenate([d.h_sh.values, d.a_sh.values]); qb = np.concatenate([d.h_qb.values, d.a_qb.values])
    resid = np.concatenate([(d.hs - d.hp).values, (d.as_ - d.ap).values])
    ok = np.isfinite(sh) & np.isfinite(resid) & np.isfinite(qb)
    cost_sh = cost_qb = 0.0
    if ok.sum() > 100:
        X = np.column_stack([sh[ok], qb[ok]])
        if X.std(axis=0).min() > 1e-6:
            c = np.linalg.lstsq(X, resid[ok], rcond=None)[0]
            cost_sh, cost_qb = float(c[0]), float(c[1])
    qbm = qb > 0.5
    return dict(games=int(len(d)), mae_margin_model=float((d.m - d.act_m).abs().mean()), mae_margin_line=float((d.line - d.act_m).abs().mean()),
                absence_cost_per_share=round(min(max(cost_sh, -40.0), 0.0), 2), qb_out_cost=round(min(max(cost_qb, -20.0), 0.0), 2),
                qb_out_check=dict(n=int(qbm.sum()), qb_out_resid=float(resid[qbm].mean()) if qbm.sum() else None, qb_in_resid=float(resid[~qbm].mean())),
                ats_all=rec(d.side != 0, "side", "cover"), ats_2pt=rec((d.m - d.line).abs() >= 2, "side", "cover"), ats_4pt=rec((d.m - d.line).abs() >= 4, "side", "cover"),
                totals_all=rec(d.ou != 0, "ou", "ou_res"), totals_3pt=rec((d.tot - d.tl).abs() >= 3, "ou", "ou_res"))


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def build_slate(df, g, weights, curves, season, horizon_days=9, now=None, qb_cost=0.0, prop_lines=None, calib=None):
    """Projections for every upcoming game in the next few days."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    g = g[(g.season == season)].copy()
    g["kick"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.tz_localize("America/New_York")
    up = g[g.home_score.isna() & (g.kick > now - pd.Timedelta(hours=5)) & (g.kick < now + pd.Timedelta(days=horizon_days))].sort_values("kick")
    done = g[g.home_score.notna()]
    prev = pd.read_csv(fetch(f"{REL}/schedules/games.csv", "nfl_games.csv", 3), low_memory=False)
    prev = prev[(prev.season == season - 1) & prev.home_score.notna()]
    tr = pd.concat([prev.assign(w=0.35), done.assign(w=1.0)])
    ratings = ridge_ratings(tr.home_team, tr.away_team, tr.home_score, tr.away_score, tr.w)

    cur = df[df.season == season]
    next_t = cur.t.max() + 1
    fac = defense_factors(df, season, next_t)
    ranks = {}
    for name in STATS:
        for pos in STATS[name]["pos"]:
            xs = sorted([(v[0], k[0]) for k, v in fac.items() if k[1] == pos and k[2] == name])
            for i, (_, team) in enumerate(xs):
                ranks[(team, pos, name)] = i + 1   # 1 = stingiest

    # latest state per player: features that INCLUDE the most recent game
    g2 = df.groupby("player_id", sort=False)
    state = {}
    for name, s in STATS.items():
        prior_eff = df.groupby("position").apply(lambda x: x[s["val"]].sum() / max(x[s["vol"]].sum(), 1), include_groups=False)
        vol = g2[s["vol"]].transform(lambda x: x.ewm(halflife=HL_VOL, min_periods=1).mean())
        num = g2[s["val"]].transform(lambda x: x.ewm(halflife=HL_EFF, min_periods=1).sum())
        den = g2[s["vol"]].transform(lambda x: x.ewm(halflife=HL_EFF, min_periods=1).sum())
        state[name] = vol * (num + df.position.map(prior_eff) * s["k"]) / (den + s["k"])
    last = df.assign(**{f"{n}_now": v for n, v in state.items()}).groupby("player_id").tail(1)
    last = last[last.season == season]
    team_last_t = cur.groupby("team").t.max()
    counts = cur.groupby("player_id").size()

    inj, out_by_team = {}, {}
    try:
        ij = pd.read_csv(fetch(f"{REL}/injuries/injuries_{season}.csv", f"nfl_inj_{season}.csv", 3), low_memory=False)
        weeks = set(int(w) for w in up.week.unique()) if len(up) else set()
        ij = ij[ij.week.isin(weeks) & ij.report_status.notna()]
        inj = dict(zip(ij.gsis_id, ij.report_status))
        for r in ij[ij.report_status.isin(OUT_STATUS)].itertuples():
            out_by_team.setdefault((int(r.week), r.team), set()).add(r.gsis_id)
    except Exception as e:  # the report is a nice-to-have
        print("injuries unavailable:", e)
    denom = pool_denoms(df)
    vol_now = {pool: g2[pool].transform(lambda x: x.ewm(halflife=HL_VOL, min_periods=1).mean()) for pool in POOL_POS}
    last = last.assign(**{f"{pool}_now": v for pool, v in vol_now.items()})
    name_by_id = dict(zip(last.player_id, last.player_display_name))

    def team_absence(week, team):
        """How much of this team's usual targets and carries is listed out, who, and whether the starter at quarterback is among them."""
        ids = out_by_team.get((int(week), team), set())
        rows = last[last.player_id.isin(ids)]
        qb = rows[(rows.position == "QB") & (rows.pass_yds_vol >= 15)]
        qb_out = 1.0 if len(qb) else 0.0
        qb_name = qb.sort_values("pass_yds_vol").player_display_name.iloc[-1] if len(qb) else None
        shares, missing = {}, []
        for pool, poss in POOL_POS.items():
            sub = rows[rows.position.isin(poss)]
            shares[pool] = min(float(sub[f"{pool}_now"].sum()) / denom[pool], 0.6)
        pooled = set(sum(POOL_POS.values(), ()))
        for r in rows.itertuples():
            if r.position not in pooled:      # a quarterback's work goes to his backup, not to this pool
                continue
            vol = max(float(getattr(r, "targets_now", 0.0)), float(getattr(r, "carries_now", 0.0)))
            if vol >= 1.5:
                missing.append((name_by_id.get(r.player_id, ""), vol))
        return shares, [n for n, _ in sorted(missing, key=lambda x: -x[1])], qb_out, qb_name

    out, seen_all = [], []
    for row in up.itertuples():
        sidelined = {}
        for tm in (row.away_team, row.home_team):
            sh, miss, qbo, qbn = team_absence(row.week, tm)
            sidelined[tm] = dict(share=sh.get("targets", 0.0), players=miss, qb_out=qbo, qb_name=qbn, shares=sh)
        pg = predict_game(ratings, row.home_team, row.away_team)
        model = None
        if pg:
            hq = sidelined[row.home_team]["qb_out"] * qb_cost
            aq = sidelined[row.away_team]["qb_out"] * qb_cost
            hp, ap = pg[0] + hq, pg[1] + aq
            m, tot = hp - ap, hp + ap
            model = dict(home_pts=hp, away_pts=ap, margin=m, total=tot, p_home=norm_cdf(m / SD_MARGIN),
                         home_pts_healthy=pg[0], away_pts_healthy=pg[1], absence_points=dict(home=hq, away=aq))
            if not pd.isna(row.spread_line):
                model["p_home_cover"] = norm_cdf((m - row.spread_line) / SD_MARGIN)
            if not pd.isna(row.total_line):
                model["p_over"] = norm_cdf((tot - row.total_line) / SD_TOTAL)
        # how far each side is favoured, for the game-script term. The posted spread when there is
        # one -- it is the sharpest read on how the game is expected to go -- and this model's own
        # margin when the schedule file has not published a line yet.
        if not pd.isna(row.spread_line):
            margin, margin_src = float(row.spread_line), "closing spread"
        elif model:
            margin, margin_src = float(model["margin"]), "model margin"
        else:
            margin, margin_src = 0.0, None
        fav_by = {row.home_team: margin, row.away_team: -margin}
        players = []
        for team, opp in ((row.away_team, row.home_team), (row.home_team, row.away_team)):
            shares = sidelined[team]["shares"]
            r_days = (row.home_rest if team == row.home_team else row.away_rest)
            r_days = 7 if pd.isna(r_days) else float(r_days)
            cand = last[(last.team == team) & (last.t >= team_last_t.get(team, 0) - 2)]
            for p in cand.itertuples():
                if counts.get(p.player_id, 0) < 3:
                    continue
                stats = {}
                for name, s in STATS.items():
                    if p.position not in s["pos"]:
                        continue
                    base = getattr(p, f"{name}_now")
                    if not (base >= s["floor"]):
                        continue
                    f, n = fac.get((opp, p.position, name), (1.0, 0))
                    W = weights[name]
                    mine = str(inj.get(p.player_id, "")) in OUT_STATUS
                    in_pool = name == "pass_yds" or p.position in POOL_POS[POOL[name]]
                    share = 0.0 if (mine or not in_pool) else shares.get(POOL[name], 0.0)
                    sc = float(script_of(fav_by.get(team, 0.0), p.position, name))
                    terms = {"w": f - 1, "b": share, "script": sc}
                    proj = base * (W["a"] + sum(W.get(k, 0.0) * v for k, v in terms.items()))
                    hist = cur[cur.player_id == p.player_id].sort_values("t")[s["val"]].tolist()
                    stats[name] = dict(proj=proj, base=base, opp_factor=f, absent_share=share, absent_lift=W.get("b", 0.0) * share,
                                       rest_days=r_days,
                                       fav_by=round(fav_by.get(team, 0.0), 1), script_source=margin_src,
                                       script_lift=W.get("script", 0.0) * sc,
                                       opp_rank=ranks.get((opp, p.position, name)), opp_games=n,
                                       last5=hist[-5:], avg=float(np.mean(hist)), median=float(np.median(hist)))
                if stats:
                    players.append(dict(id=p.player_id, name=p.player_display_name, pos=p.position, team=team, opp=opp,
                                        status=inj.get(p.player_id), stats=stats))
        gkey = (norm_name(TEAMS.get(row.away_team, row.away_team)), norm_name(TEAMS.get(row.home_team, row.home_team)))
        bets_here, far_here, seen_here = pick_bets(players, {k: dict(label=v["label"], market=v["market"]) for k, v in STATS.items()},
                                        weights, curves, FLOORS_BET, MIN_OPP_GAMES, (prop_lines or {}).get(gkey), calib=calib)
        seen_all += seen_here
        out.append(dict(id=row.game_id, time=row.kick.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), week=int(row.week), season=int(season),
                        away=TEAMS.get(row.away_team, row.away_team), home=TEAMS.get(row.home_team, row.home_team),
                        away_abbr=row.away_team, home_abbr=row.home_team,
                        line=dict(spread_home=None if pd.isna(row.spread_line) else -float(row.spread_line), total=None if pd.isna(row.total_line) else float(row.total_line),
                                  ml_home=None if pd.isna(row.home_moneyline) else int(row.home_moneyline), ml_away=None if pd.isna(row.away_moneyline) else int(row.away_moneyline),
                                  source="nflverse schedule file"),
                        model=model, players=players,
                        bets=bets_here, far_from_market=far_here,
                        sidelined={t: {k: v for k, v in d.items() if k != "shares"} for t, d in sidelined.items()}))
    defense = [dict(team=k[0], pos=k[1], stat=k[2], factor=v[0], games=v[1], rank=ranks.get(k)) for k, v in fac.items() if k[1] in STATS[k[2]]["pos"]]
    return out, defense, bool(out_by_team), seen_all


def run(season, verbose=True, prop_lines=None, calib=None):
    seasons = [season - 3, season - 2, season - 1, season]
    df = add_absence(add_baselines(load(seasons)), seasons)
    df = add_script(df)
    df = add_matchup(df, seasons)
    g = games()
    weights, curves, report = fit(df, [season - 2], [season - 1])
    # refit weights and curves on both finished seasons for live use
    weights_live, curves_live, _ = fit(df, [season - 2, season - 1], [season])
    team_abs = {(sn, int(wk), tm): (sh, qb) for sn, wk, tm, sh, qb in
                zip(df.season, df.week, df.team, df.team_absent, df.qb_out)}
    gm = game_model_backtest(g, [season - 2, season - 1], team_abs)
    slate, defense, has_inj, seen = build_slate(df, g, weights_live, curves_live, season, qb_cost=gm["qb_out_cost"], prop_lines=prop_lines, calib=calib)
    meta = {k: dict(label=v["label"], market=v["market"], integer=True) for k, v in STATS.items()}
    doc = clean(dict(sport="nfl", season=season, stats=meta, weights=weights_live, curves=curves_live, games=slate, defense=defense, injury_report=has_inj, calibration=calib or {},
                      backtest=dict(props=report, test_season=season - 1, train_season=season - 2, games=gm),
                      through_week=int(df[df.season == season].week.max()) if (df.season == season).any() else None))
    return df, doc, seen


if __name__ == "__main__":
    import json, sys
    _, out, _seen = run(int(sys.argv[1]) if len(sys.argv) > 1 else 2026)
    bt = out["backtest"]
    for k, v in bt["props"].items():
        sr = v['short_rotation']
        print(f"{k:11s} n={v['n']:5d} a={v['scale']} w={v['weight']} b={v['absence']} script={v['script']}  MAE model {v['mae_model']:.3f} | no absence {v['mae_no_absence']:.3f} | no script {v['mae_no_script']:.3f} | season avg {v['mae_season_avg']:.3f}")
        gs = v['game_script']
        print(f"            game script: favoured (n={gs['n_fav']}) actual/base {gs['favoured_vs_base']} vs underdog (n={gs['n_dog']}) {gs['underdog_vs_base']}")
        print(f"            depleted (n={sr['n']}): actual/base {sr['actual_vs_base']} vs full {sr['full_vs_base']:.3f}")
        print("            calib:", " ".join(f"{c['predicted']:.2f}->{c['actual']:.2f}({c['n']})" for c in v["calibration"]))
    print("games:", json.dumps(bt["games"]))
    print("slate:", len(out["games"]), "games;", sum(len(x["players"]) for x in out["games"]), "players; live weights", out["weights"])
