# Pick Board

A personal board of matchup-based stat projections and fair prices for NFL and NBA (MLB and tennis show market lines only for now).

## How it works

- `pipeline/` runs every hour in GitHub Actions. It downloads public stats files (nflverse, sportsdataverse), builds player projections adjusted for the opposing defense, who is ruled out, and the expected shape of the game, tests them on a held-out season, and writes `data/*.json`.
- `index.html` and `assets/` are a static site that reads those files. Nothing is computed on a server at view time.
- Lines: the NFL uses the free nflverse schedule lines. Set an `ODDS_API_KEY` repository secret (the-odds-api.com) to load multi-book lines for every sport, and player prop lines when the credit balance allows.
- bet365 is not in any free feed. Its line and price are typed in on the site.

## Setup

1. Settings → Pages → Deploy from a branch → `main` / root.
2. Optional: Settings → Secrets and variables → Actions → New repository secret named `ODDS_API_KEY`.
3. Actions → Update data → Run workflow, to build the first data set.

## Game script

Each projection carries how far its team is expected to win or lose by: the closing spread for the NFL, this
model's own rating margin for the NBA. Both are pre-game numbers, and the weight is fitted per stat on past
seasons rather than assumed, so a stat only moves where the spread actually moved results.

Where it lands is not where you would first guess. In the NFL it is almost entirely a rushing effect: a
favourite runs more often *and* further per carry, so the two compound, and a ten-point favourite's back
gains about 7%. Passing barely moves, because a trailing team drops back more often but gains less per
throw (6.5 yards an attempt for big underdogs against 7.6 for big favourites) and the two cancel in yards.
The play mix shifts exactly as expected -- big favourites run on 48% of snaps against 43% for big
underdogs -- it just does not survive into passing *yards*. Quarterback rushing is left out: that yardage
comes from scrambles on dropbacks, and carrying the running back effect over to them made the held-out
season worse.

In the NBA the favourite's side produces slightly more than its own form suggests, on every stat and every
season tried. Separately, once a game is expected to be decided by twelve or more, rotation players run
about 3% under their minutes baseline against about 1% in close games; that part is applied to points and
pts+reb+ast, the two stats it held up on, and left off rebounds, assists and threes, where the coefficient
changed sign between seasons.

## Tested, and not tested

The projections are checked against game results on a season the model did not see. They have not been checked against sportsbook prop lines, so they show which outcomes are likelier, not that betting them is profitable. The Odds API path has not been run against the live service yet.

21+. For information and entertainment only. Gambling problem? Indiana: 1-800-9-WITH-IT. National: 1-800-GAMBLER.
