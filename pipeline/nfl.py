"""NFL: player projections from usage, efficiency and opponent-adjusted defense vs position."""
import math
import numpy as np
import pandas as pd
from common import fetch, ew_prior, ew_sum_prior, ratio_curves, count_curve, matchup_check, p_over, calibration, ridge_ratings, predict_game, clean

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
SD_MARGIN, SD_TOTAL = 13.3, 13.6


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


def fit_scale(base, f, actual):
    """Least squares for actual = base * (a + w * (factor - 1)). a corrects overall bias, w is the matchup weight."""
    X = np.column_stack([base, base * (f - 1)])
    a, w = np.linalg.lstsq(X, actual, rcond=None)[0]
    return round(float(a), 3), round(float(min(max(w, 0.0), 1.5)), 3)


def eligible(df, name):
    s = STATS[name]
    return df[(df.position.isin(s["pos"])) & (df.n_prior >= 3) & (df[f"{name}_base"] >= s["floor"]) & (df[s["vol"]] + df[s["val"]] > -1)]


def fit(df, train_seasons, test_seasons):
    """Pick how much weight the matchup deserves on the training seasons, then score it on the test season."""
    report, weights, curves = {}, {}, {}
    for name, s in STATS.items():
        e = eligible(df, name)
        tr, te = e[e.season.isin(train_seasons)], e[e.season.isin(test_seasons)]
        a, w = fit_scale(tr[f"{name}_base"].values, tr[f"{name}_def"].values, tr[s["val"]].values)
        weights[name] = dict(a=a, w=w)
        proj_tr = tr[f"{name}_base"] * (a + w * (tr[f"{name}_def"] - 1))
        curves[name] = count_curve(proj_tr, tr[s["val"]]) if s.get("count") else ratio_curves(proj_tr, tr[s["val"]])
        proj = te[f"{name}_base"] * (a + w * (te[f"{name}_def"] - 1))
        season_avg = te.groupby(["player_id", "season"])[s["val"]].transform(lambda x: x.shift().expanding().mean())
        ok = season_avg.notna()
        rel = te[s["val"]] / te[f"{name}_base"]
        soft, tough = te[f"{name}_def"] >= te[f"{name}_def"].quantile(0.8), te[f"{name}_def"] <= te[f"{name}_def"].quantile(0.2)
        med = te.groupby("player_id")[s["val"]].transform("median")
        cal = calibration(curves[name], proj.values, te[s["val"]].values)
        mc = matchup_check(curves[name], (te[f"{name}_base"] * a).values, proj.values, te[f"{name}_def"].values, te[s["val"]].values)
        report[name] = dict(label=s["label"], n=int(len(te)), weight=w, scale=a,
                            mae_model=float((te[s["val"]] - proj).abs().mean()),
                            mae_no_matchup=float((te[s["val"]] - te[f"{name}_base"]).abs().mean()),
                            mae_season_avg=float((te[s["val"]][ok] - season_avg[ok]).abs().mean()),
                            soft_vs_base=float(rel[soft].mean()), tough_vs_base=float(rel[tough].mean()),
                            soft_over_median=float((te[s["val"]][soft] > med[soft]).mean()), tough_over_median=float((te[s["val"]][tough] > med[tough]).mean()),
                            matchup=mc,
                            calibration=[dict(predicted=float(r.predicted), actual=float(r.actual), n=int(r.n)) for r in cal.itertuples()])
    return weights, curves, report


def game_model_backtest(g, seasons):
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
                res.append(dict(m=p[0] - p[1], tot=p[0] + p[1], line=row.spread_line, tl=row.total_line, act_m=row.home_score - row.away_score, act_t=row.home_score + row.away_score))
    d = pd.DataFrame(res)
    d["side"] = np.sign(d.m - d.line); d["cover"] = np.sign(d.act_m - d.line)
    d["ou"] = np.sign(d.tot - d.tl); d["ou_res"] = np.sign(d.act_t - d.tl)
    def rec(mask, a, b):
        x = d[mask & (d[b] != 0)]
        return dict(n=int(len(x)), hit=float((x[a] == x[b]).mean()) if len(x) else None)
    return dict(games=int(len(d)), mae_margin_model=float((d.m - d.act_m).abs().mean()), mae_margin_line=float((d.line - d.act_m).abs().mean()),
                ats_all=rec(d.side != 0, "side", "cover"), ats_2pt=rec((d.m - d.line).abs() >= 2, "side", "cover"), ats_4pt=rec((d.m - d.line).abs() >= 4, "side", "cover"),
                totals_all=rec(d.ou != 0, "ou", "ou_res"), totals_3pt=rec((d.tot - d.tl).abs() >= 3, "ou", "ou_res"))


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def build_slate(df, g, weights, curves, season, horizon_days=9, now=None):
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

    inj = {}
    try:
        ij = pd.read_csv(fetch(f"{REL}/injuries/injuries_{season}.csv", f"nfl_inj_{season}.csv", 3), low_memory=False)
        wk = int(up.week.min()) if len(up) else None
        ij = ij[(ij.week == wk) & ij.report_status.notna()]
        inj = dict(zip(ij.gsis_id, ij.report_status))
    except Exception as e:  # the report is a nice-to-have
        print("injuries unavailable:", e)

    out = []
    for row in up.itertuples():
        pg = predict_game(ratings, row.home_team, row.away_team)
        model = None
        if pg:
            m, tot = pg[0] - pg[1], pg[0] + pg[1]
            model = dict(home_pts=pg[0], away_pts=pg[1], margin=m, total=tot, p_home=norm_cdf(m / SD_MARGIN))
            if not pd.isna(row.spread_line):
                model["p_home_cover"] = norm_cdf((m - row.spread_line) / SD_MARGIN)
            if not pd.isna(row.total_line):
                model["p_over"] = norm_cdf((tot - row.total_line) / SD_TOTAL)
        players = []
        for team, opp in ((row.away_team, row.home_team), (row.home_team, row.away_team)):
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
                    proj = base * (weights[name]["a"] + weights[name]["w"] * (f - 1))
                    hist = cur[cur.player_id == p.player_id].sort_values("t")[s["val"]].tolist()
                    stats[name] = dict(proj=proj, base=base, opp_factor=f, opp_rank=ranks.get((opp, p.position, name)), opp_games=n,
                                       last5=hist[-5:], avg=float(np.mean(hist)), median=float(np.median(hist)))
                if stats:
                    players.append(dict(id=p.player_id, name=p.player_display_name, pos=p.position, team=team, opp=opp,
                                        status=inj.get(p.player_id), stats=stats))
        out.append(dict(id=row.game_id, time=row.kick.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), week=int(row.week),
                        away=TEAMS.get(row.away_team, row.away_team), home=TEAMS.get(row.home_team, row.home_team),
                        away_abbr=row.away_team, home_abbr=row.home_team,
                        line=dict(spread_home=None if pd.isna(row.spread_line) else -float(row.spread_line), total=None if pd.isna(row.total_line) else float(row.total_line),
                                  ml_home=None if pd.isna(row.home_moneyline) else int(row.home_moneyline), ml_away=None if pd.isna(row.away_moneyline) else int(row.away_moneyline),
                                  source="nflverse schedule file"),
                        model=model, players=players))
    defense = [dict(team=k[0], pos=k[1], stat=k[2], factor=v[0], games=v[1], rank=ranks.get(k)) for k, v in fac.items() if k[1] in STATS[k[2]]["pos"]]
    return out, defense


def run(season, verbose=True):
    seasons = [season - 3, season - 2, season - 1, season]
    df = add_matchup(add_baselines(load(seasons)), seasons)
    g = games()
    weights, curves, report = fit(df, [season - 2], [season - 1])
    # refit weights and curves on both finished seasons for live use
    weights_live, curves_live, _ = fit(df, [season - 2, season - 1], [season])
    gm = game_model_backtest(g, [season - 2, season - 1])
    slate, defense = build_slate(df, g, weights_live, curves_live, season)
    meta = {k: dict(label=v["label"], market=v["market"], integer=True) for k, v in STATS.items()}
    return clean(dict(sport="nfl", season=season, stats=meta, weights=weights_live, curves=curves_live, games=slate, defense=defense,
                      backtest=dict(props=report, test_season=season - 1, train_season=season - 2, games=gm),
                      through_week=int(df[df.season == season].week.max()) if (df.season == season).any() else None))


if __name__ == "__main__":
    import json, sys
    out = run(int(sys.argv[1]) if len(sys.argv) > 1 else 2026)
    bt = out["backtest"]
    for k, v in bt["props"].items():
        print(f"{k:11s} n={v['n']:5d} a={v['scale']} w={v['weight']}  MAE model {v['mae_model']:.2f} | no matchup {v['mae_no_matchup']:.2f} | season avg {v['mae_season_avg']:.2f}"
              f"  soft D x{v['soft_vs_base']:.3f} tough D x{v['tough_vs_base']:.3f}  over-own-median soft {v['soft_over_median']:.3f} tough {v['tough_over_median']:.3f}")
        print("            calib:", " ".join(f"{c['predicted']:.2f}->{c['actual']:.2f}({c['n']})" for c in v["calibration"]))
    print("games:", json.dumps(bt["games"]))
    print("slate:", len(out["games"]), "games;", sum(len(x["players"]) for x in out["games"]), "players; live weights", out["weights"])
