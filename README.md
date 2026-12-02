# Pick Board

A personal board of matchup-based stat projections and fair prices for NFL and NBA (MLB and tennis show market lines only for now).

## How it works

- `pipeline/` runs every hour in GitHub Actions. It downloads public stats files (nflverse, sportsdataverse), builds player projections adjusted for the opposing defense, tests them on a held-out season, and writes `data/*.json`.
- `index.html` and `assets/` are a static site that reads those files. Nothing is computed on a server at view time.
- Lines: the NFL uses the free nflverse schedule lines. Set an `ODDS_API_KEY` repository secret (the-odds-api.com) to load multi-book lines for every sport, and player prop lines when the credit balance allows.
- bet365 is not in any free feed. Its line and price are typed in on the site.

## Setup

1. Settings → Pages → Deploy from a branch → `main` / root.
2. Optional: Settings → Secrets and variables → Actions → New repository secret named `ODDS_API_KEY`.
3. Actions → Update data → Run workflow, to build the first data set.

## Tested, and not tested

The projections are checked against game results on a season the model did not see. They have not been checked against sportsbook prop lines, so they show which outcomes are likelier, not that betting them is profitable. The Odds API path has not been run against the live service yet.

21+. For information and entertainment only. Gambling problem? Indiana: 1-800-9-WITH-IT. National: 1-800-GAMBLER.
