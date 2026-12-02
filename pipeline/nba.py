"""NBA: player projections from minutes, per-minute production and opponent-adjusted defense vs position."""
import json
import math
import numpy as np
import pandas as pd
from common import fetch, norm_name, ew_prior, ew_sum_prior, ratio_curves, count_curve, matchup_check, calibration, ridge_ratings, predict_game, clean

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
SD_MARGIN, SD_TOTAL = 12.5, 18.0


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


def fit_scale(base, f, actual):
    X = np.column_stack([base, base * (f - 1)])
    a, w = np.linalg.lstsq(X, actual, rcond=None)[0]
    return round(float(a), 3), round(float(min(max(w, 0.0), 1.5)), 3)


def eligible(df, name):
    return df[(df.n_prior >= 5) & (df.min_proj >= MIN_FLOOR) & (df[f"{name}_base"] >= STATS[name]["floor"])]


def fit(df, train, test):
    weights, curves, report = {}, {}, {}
    for name, s in STATS.items():
        e = eligible(df, name)
        tr, te = e[e.season.isin(train)], e[e.season.isin(test)]
        a, w = fit_scale(tr[f"{name}_base"].values, tr[f"{name}_def"].values, tr[s["col"]].values)
        weights[name] = dict(a=a, w=w)
        ptr = tr[f"{name}_base"] * (a + w * (tr[f"{name}_def"] - 1))
        curves[name] = count_curve(ptr, tr[s["col"]]) if s.get("count") else ratio_curves(ptr, tr[s["col"]])
        if te.empty:
            continue
        proj = te[f"{name}_base"] * (a + w * (te[f"{name}_def"] - 1))
        savg = te.groupby(["player_id", "season"])[s["col"]].transform(lambda x: x.shift().expanding().mean())
        ok = savg.notna()
        rel = te[s["col"]] / te[f"{name}_base"]
        soft, tough = te[f"{name}_def"] >= te[f"{name}_def"].quantile(0.8), te[f"{name}_def"] <= te[f"{name}_def"].quantile(0.2)
        med = te.groupby("player_id")[s["col"]].transform("median")
        cal = calibration(curves[name], proj.values, te[s["col"]].values)
        mc = matchup_check(curves[name], (te[f"{name}_base"] * a).values, proj.values, te[f"{name}_def"].values, te[s["col"]].values)
        report[name] = dict(label=s["label"], n=int(len(te)), weight=w, scale=a,
                            mae_model=float((te[s["col"]] - proj).abs().mean()), mae_no_matchup=float((te[s["col"]] - te[f"{name}_base"]).abs().mean()),
                            mae_season_avg=float((te[s["col"]][ok] - savg[ok]).abs().mean()),
                            soft_vs_base=float(rel[soft].mean()), tough_vs_base=float(rel[tough].mean()),
                            soft_over_median=float((te[s["col"]][soft] > med[soft]).mean()), tough_over_median=float((te[s["col"]][tough] > med[tough]).mean()),
                            matchup=mc,
                            calibration=[dict(predicted=float(r.predicted), actual=float(r.actual), n=int(r.n)) for r in cal.itertuples()])
    return weights, curves, report


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def game_backtest(sched_prev, sched_cur):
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
            if p:
                res.append(dict(m=p[0] - p[1], t=p[0] + p[1], am=row.home_score - row.away_score, tt=row.home_score + row.away_score))
    d = pd.DataFrame(res)
    return dict(games=int(len(d)), winner_hit=float((np.sign(d.m) == np.sign(d.am)).mean()), mae_margin=float((d.m - d.am).abs().mean()), mae_total=float((d.t - d.tt).abs().mean()))


def build_slate(df, sched, sched_prev, weights, season, horizon_days=4, now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    sched = sched.copy(); sched["tip"] = pd.to_datetime(sched.date, utc=True)
    done = sched[sched.status_type_completed]
    up = sched[(~sched.status_type_completed) & (sched.tip > now - pd.Timedelta(hours=4)) & (sched.tip < now + pd.Timedelta(days=horizon_days))].sort_values("tip")
    tr = pd.concat([sched_prev[sched_prev.status_type_completed].assign(w=0.3), done.assign(w=1.0)])
    ratings = ridge_ratings(tr.home_display_name, tr.away_display_name, tr.home_score, tr.away_score, tr.w, lam=6.0)

    cur = df[df.season == season]
    fac = defense_factors(cur)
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

    out = []
    for row in up.itertuples():
        home, away = row.home_display_name, row.away_display_name
        pg = predict_game(ratings, home, away)
        model = None
        if pg:
            model = dict(home_pts=pg[0], away_pts=pg[1], margin=pg[0] - pg[1], total=pg[0] + pg[1], p_home=norm_cdf((pg[0] - pg[1]) / SD_MARGIN))
        players = []
        for team, opp in ((row.away_abbreviation, row.home_abbreviation), (row.home_abbreviation, row.away_abbreviation)):
            td = team_dates.get(team, [])
            if not td:
                continue
            recent_cut = td[-3] if len(td) >= 3 else td[0]
            cand = last[(last.team == team) & (last.date >= recent_cut) & (last.min_now >= MIN_FLOOR)]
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
                    stats[name] = dict(proj=base * (weights[name]["a"] + weights[name]["w"] * (f - 1)), base=base, opp_factor=f,
                                       opp_rank=ranks.get((opp, p.pos, name)), opp_games=n, last5=hist[-5:], avg=float(np.mean(hist)), median=float(np.median(hist)))
                if stats:
                    hurt = inj.get(norm_name(p.athlete_display_name))
                    status = hurt["status"] if hurt else (None if p.date >= td[-1] else "Missed last game")
                    players.append(dict(id=str(p.player_id), name=p.athlete_display_name, pos=p.pos, team=team, opp=opp, minutes=float(p.min_now),
                                        status=status, status_detail=(hurt or {}).get("detail") or None, stats=stats))
        out.append(dict(id=str(row.game_id), time=row.tip.strftime("%Y-%m-%dT%H:%M:%SZ"), away=NAME_FIX.get(away, away), home=NAME_FIX.get(home, home),
                        away_abbr=row.away_abbreviation, home_abbr=row.home_abbreviation, line=None, model=model, players=players))
    defense = [dict(team=k[0], pos=k[1], stat=k[2], factor=v[0], games=v[1], rank=ranks.get(k)) for k, v in fac.items()]
    return out, defense, len(inj)


def run(season):
    seasons = [season - 3, season - 2, season - 1, season]
    df = add_matchup(add_baselines(load(seasons)), seasons)
    weights, curves, report = fit(df, [season - 2], [season - 1])
    weights_live, curves_live, _ = fit(df, [season - 2, season - 1], [])
    sched, sched_prev, sched_pp = schedule(season), schedule(season - 1), schedule(season - 2)
    gm = game_backtest(sched_pp, sched_prev)
    slate, defense, n_inj = build_slate(df, sched, sched_prev, weights_live, season)
    meta = {k: dict(label=v["label"], market=v["market"], integer=True) for k, v in STATS.items()}
    return clean(dict(sport="nba", season=season, stats=meta, weights=weights_live, curves=curves_live, games=slate, defense=defense,
                      backtest=dict(props=report, test_season=season - 1, train_season=season - 2, games=gm),
                      injury_report=n_inj > 0, through_date=str(df[df.season == season].date.max().date())))


if __name__ == "__main__":
    import json, sys
    out = run(int(sys.argv[1]) if len(sys.argv) > 1 else 2027)
    for k, v in out["backtest"]["props"].items():
        print(f"{k:9s} n={v['n']:6d} a={v['scale']} w={v['weight']}  MAE model {v['mae_model']:.2f} | no matchup {v['mae_no_matchup']:.2f} | season avg {v['mae_season_avg']:.2f}"
              f"  soft x{v['soft_vs_base']:.3f} tough x{v['tough_vs_base']:.3f}  over-own-median soft {v['soft_over_median']:.3f} tough {v['tough_over_median']:.3f}")
        print("          calib:", " ".join(f"{c['predicted']:.2f}->{c['actual']:.2f}({c['n']})" for c in v["calibration"]))
    print("games:", json.dumps(out["backtest"]["games"]))
    print("slate:", len(out["games"]), "games;", sum(len(x["players"]) for x in out["games"]), "players; weights", out["weights"], "through", out["through_date"])
    for gm in out["games"][:3]:
        print(gm["time"], gm["away"], "@", gm["home"], {k: round(v, 1) for k, v in gm["model"].items()}, len(gm["players"]))
