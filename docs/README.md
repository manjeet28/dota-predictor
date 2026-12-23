# dota-predictor

Pro-match predictor: Radiant win probability, duration distribution, total and per-team kills.

```bash
.venv/bin/python fetch.py constants
.venv/bin/python fetch.py train --days 1095         # OpenDota explorer pull, yearly chunks -> data/*.json
.venv/bin/python fetch.py pubs                      # weekly divine+ pub hero stats -> data/pub_hero_weeks.json (resumable)
.venv/bin/python fetch.py live                      # per-minute gold/xp, buildings, Roshan, kill times -> data/pro_live.json
.venv/bin/python dataset.py                         # -> data/matches.parquet
.venv/bin/python odds.py fetch && .venv/bin/python odds.py join   # Polymarket pre-game prices -> data/odds.parquet
.venv/bin/python model.py evaluate                  # walk-forward CV -> data/evaluation.csv
.venv/bin/python model.py train                     # -> data/model.pkl
.venv/bin/python model.py evaluate --profile tier2 && .venv/bin/python model.py train --profile tier2   # -> data/model_t2.pkl
.venv/bin/python live.py evaluate && .venv/bin/python live.py train   # in-game models -> data/live_model.pkl
.venv/bin/python model.py predict --radiant "Team Spirit" --dire "Xtreme Gaming" \
  --r "Chaos Knight,Puck,Mars,Tusk,Lich" --d "Medusa,Storm Spirit,Sand King,Venomancer,Disruptor" \
  --bo 3 --game 1 --first-pick radiant --premium --league 20208 --pm   # or --odds 0.62
```

Pre-draft: leave all hero fields empty (or omit --r/--d) and the draft features fall back to neutral values,
so teams, form, context and market carry the prediction. Before a series, Radiant/Dire are unknown too;
average the two side assignments for a side-neutral number.

GUI: `.venv/bin/python app.py` then open http://localhost:8765 (team and hero autocomplete, optional odds
field, "Fetch Polymarket" button, all three predictions). Standard library only; the form is remembered in
the browser.

Refresh before a tournament day: `fetch.py train --days 7` (re-fetches that window and merges into the existing files), `dataset.py`, `fetch.py pubs` and `fetch.py live` (only missing
weeks/matches), `model.py train`, `live.py train`.

Two profiles (`PROFILES` in model.py). `tier1` is the default: trained and rated on tier-1 main events only, saved as
data/model.pkl. `tier2` (`--profile tier2`, data/model_t2.pkl) trains and replays ratings on main + tier-1 qualifiers +
named tier-2 circuits (`TIER2` list: DreamLeague Division 2, EPL / European Pro League, ESL Challenger, CCT, BetBoom
Streamers Battle, 1win Series/Essence, Premier Series, Clavision, FISSURE Special, closed qualifiers, Predator League,
NADCL and similar) and is evaluated on the qualifier + tier-2 games only. The big online grinders (Ultras Dota Pro
League, Ancients League, SIVVIT, Boss Battle, Party To Play, the Chinese ladder leagues) stay 'other' and are never
used: that is where match fixing lives, and an all-tier ratings replay made tier-1 predictions worse. The GUI and
`live.py games` pick the bundle by the game's league tier (tier-1 events use model.pkl, qualifiers and tier-2 use
model_t2.pkl when it exists); the form has an "Event tier" selector.

Each profile carries a draft weight. `Models` fits a draft-only sub-model (hero, pair, counter, pub and player-hero
features, no ratings or form) next to the full LightGBM + logistic pair, and `p_model` is a logit blend
`(1 - draft_w) * full + draft_w * draft`. `evaluate` prints a sweep over 0 / 0.15 / 0.3 / 0.5. Walk-forward on
Aug-Dec 2026: for tier-2 games the pooled log-loss is 0.6199 at 0, 0.6190 at 0.15, 0.6200 at 0.3 and 0.6247 at 0.5, so
tier2 uses 0.15; for tier-1 the sweep is flat (0.636 / 0.635 / 0.635 / 0.637) and the profile keeps 0. Draft-only on its
own is clearly weaker than the full model on both tiers (tier-1 ll ~0.64-0.69 vs ~0.60-0.67), which matches the published
experience: draft-alone models top out around 58-65% accuracy.

Tier-2 profile walk-forward (1,370 qualifier/tier-2 games, Aug-Dec 2026): ensemble log-loss 0.59-0.65, accuracy 64-68%;
on the 845 games with a Polymarket price it beats the market in five of six folds (e.g. Dec: 0.558 vs 0.608, Oct: 0.610
vs 0.625; Sep is the exception at 0.654 vs 0.642). The raw rating is much weaker on tier 2 (OpenSkill log-loss up to
0.75 in Oct) because rosters churn, so the model leans on form and draft there.

Training data for the default profile is tier-1 main events only (`TRAIN_TIERS = {'main'}` in model.py; `league_tier()` classifies
league names: TI, EWC, Riyadh, DreamLeague main, ESL One, BLAST Slam, PGL Wallachia, FISSURE Universe and
Playground, Elite League, Games of the Future, BetBoom Dacha). Any name containing "qualif" or "road to" is
'qual'; tier-2/3 online leagues are 'other' (fixing-prone). Both are fetched but excluded; set TRAIN_TIERS to
{'main','qual'} to add qualifiers. History is 3 years (6,230 tier-1 games, Dec 2023 on). Going from 1 to 3
years cut model log-loss on the Nov 2026 fold from 0.70 to 0.66 and on BLAST Slam IX from 0.68 to 0.65, with
better-calibrated duration and kills bands; the raw OpenSkill rating got slightly worse, the model absorbs it.

Inactivity decay (`INACTIVITY_DAYS` = 120, `INACTIVITY_MU_SHRINK` = 0.5): a team's rating is pulled toward the prior in
proportion to how long it has been since its last training-set game (after a week away; fully after 120 days, mu halfway to
the prior). Sigma widening alone does nothing because OpenSkill's sigma stays near the prior anyway. Motivation: Team
Resilience entered DreamLeague S30 rated mu 37 off 16 TI/EWC games from August and lost to two Division-2 entrants rated at the
prior; with decay they would have entered near 61% vs an unrated team instead of 82%. Walk-forward: raw rating log-loss
0.69-0.77 -> 0.66-0.72, ensemble log-loss marginally better on 4 of 6 folds, accuracy never lower.

Rating tiers (`RATING_TIERS`, default `{'main': 1.0}`): team and player OpenSkill ratings can be replayed over more tiers
than the win model trains on, each non-training tier applying a partial update (0.5 = half-way to the rated result), so that
Division-2 entrants arrive with a rating instead of the prior. Tried 2026-12-05 after Team Resilience lost to two such teams:
every weighting (1/1/1, 1/.75/.5, 1/.5/.25 for main/qual/other) was worse walk-forward than tier-1 only with inactivity decay
(mean ensemble log-loss 0.630 -> 0.634-0.636, accuracy 66.3% -> 64.4-65.3%, worst on the Nov 2026 / 7.42 / BLAST Slam IX
folds); only the Sep-Oct folds improved slightly. Tier-2/3 results are too noisy to transfer, so it stays off.

Pub hero stats: `fetch.py pubs` aggregates OpenDota's public_matches sample (divine+ ranked all-pick,
roughly 250k-700k games a week; OpenDota keeps about one year) into weekly per-hero picks, wins and duration.
The model keeps a running per-hero table (cumulative within a patch, discounted by PATCH_DISCOUNT at a patch
change) and adds per-side mean pub win rate, pick rate and duration plus their difference. Only the win
models use them (`Models.reg_cols`): on walk-forward folds they gave a small, consistent gain for win
(about 0.003-0.01 log-loss on 4 of 5 folds) and made duration/kills worse on 7.42. Weeks are applied when
their start date passes, so the current week's pubs are visible a few days early; pub results are not the
target so this leak is negligible.

Patch decay: at every patch boundary team and player OpenSkill ratings have sigma reset to the default
(PATCH_SIGMA_INFLATE=1.0) and mu kept (PATCH_MU_SHRINK=0.0), so ratings re-learn quickly on a new patch.
Tuned on walk-forward folds: it cuts the ratings-only log-loss on 7.42 from 0.84 to ~0.72, while the full
model/blend are unchanged within noise because they already discount stale ratings.

Live mode (`live.py`, GUI "Live state" section): once a game is running, the in-game state replaces most of
the pre-match uncertainty. Training rows are every tier-1 game at checkpoint minutes 5-60 (63k rows) with the
pre-match features plus: minute, Radiant net-worth lead, XP lead, 5-minute gold slope, kills per side, towers
and barracks lost per side, Roshan kills. Targets are the winner, the remaining duration (quantile LightGBM with
a conformal 80% band, added to the elapsed time) and the remaining kills (Poisson rate per remaining minute x
predicted remaining duration, added to the kills so far). XP lead and gold slope are hidden in half the training
rows so a single snapshot without them still predicts sensibly. "Fetch live state" reads OpenDota's /live list
(Steam's top live games; pro games appear there with league_id, gold lead, kills, building bitmask, heroes, about
2 min spectator delay; no XP, no Roshan). With STEAM_KEY set, Steam's GetLiveLeagueGames is used instead and adds
XP and per-side building states. CLI: `live.py feed --radiant X --dire Y` or `live.py predict ... --minute 20
--gold -3500 --kills 8,12 --towers 3,1`.

Auto-discovery (`live.py games`, GUI "Live tier-1 games" panel at the top, refreshed every 60 s): every league
game on the OpenDota /live list whose league name passes `league_tier() == 'main'` (league names come from
/api/leagues, cached in data/leagues.json; "all league games" shows the rest too) gets a pre-match prediction
from the actual teams (matched by team id) and draft, blended with the Polymarket price when a market exists, and
a live update once the feed shows minute 5+. Finished games (deactivate_time set) drop off and the next game of the
series appears as a new row; its game number is 1 + the matches OpenDota already holds for that series_id (Polymarket's
lowest open game market is the fallback). The pre-match row assumes a Bo3 and Radiant first pick. OpenDota's live feed for pro games
runs ~15 minutes behind the broadcast (the `delay` field), so the live numbers describe the state 15 minutes ago.
"load" copies a game into the form so you can edit the state (e.g. add the XP lead or Roshan kills) and re-predict.

Over/under line: every prediction also carries `dur_over`, P(game longer than `DUR_LINE` = 40 min), from the empirical
distribution of calibration-slice residuals scaled by the conformal band width (the median used for those residuals is fit on
the training slice only, otherwise the probabilities come out overconfident). The residuals are median-centred: the calibration
slice is more recent than the fit slice and games drifted longer over the years, so uncentred residuals sat 6-10% above zero and
pushed every over call up by ~8 points (predicted 62-69% over vs 53-59% actual on Sep-Dec 2026 folds, Brier worse than the base
rate). Centred, predicted over sits at 53-60% and the Brier score matches the base rate: the duration model barely beats the
median, so treat it as a lean, not an edge. Recency-weighting the duration fit (half-life 30-60 d) was tried and is clearly worse. The live model gives the same number from the
remaining-time quantiles.

Live results (walk-forward, Aug-Nov 2026 folds pooled, 568 games; `live.py evaluate` -> data/live_evaluation.csv):

| minute | win log-loss live / pre-match | accuracy | duration MAE live / pre (min) | kills MAE live / pre |
|---|---|---|---|---|
| 5  | 0.62 / 0.63 | 66% | 9.4 / 9.5 | 11.5 / 11.5 |
| 10 | 0.57 / 0.63 | 72% | 9.1 / 9.5 | 11.0 / 11.5 |
| 20 | 0.51 / 0.64 | 75% | 8.4 / 9.3 | 9.9 / 11.3 |
| 30 | 0.45 / 0.66 | 79% | 7.5 / 8.9 | 8.6 / 11.1 |
| 40 | 0.45 / 0.67 | 81% | 7.3 / 11.4 | 8.1 / 13.0 |

Past minute 40 only the close games are still running, so win log-loss drifts back up to ~0.5 while duration and
kills keep improving. The minute-20 number is near the ceiling the gold lead allows (a binned-gold predictor alone
scores ~0.53), i.e. pro games are genuinely open at 20 minutes. Design notes, learned the hard way: feeding the 200+
pre-match columns into the checkpoint rows leaks (one game's checkpoints share identical pre-match values, so trees
fingerprint games), and even a compact additive pre-match block keeps a favourite's prior at full weight all game.
The live models therefore take the pre-match block as three out-of-fold numbers (`pre_oof()`: the pre-match models
refit every month, cached in data/pre_oof.parquet) and the win head is a logistic stack of pre-match logit, market
logit and the live-only LightGBM logit, each also multiplied by minute, so the prior's weight falls as the game
goes on (about 0.55 at minute 5, 0.4 at 40). Band coverage stays ~80% for both duration and kills.

Tried and rejected (2026-12-02): a market-implied team rating (an Elo fitted causally to Polymarket prices, carried
into unpriced games) made the win model worse on every pooled fold (0.643 -> 0.653 log-loss) and left duration and
kills within noise; Polymarket Dota coverage only starts April 2026, so the ratings are young and most tier-1 test
games already carry their own price. Beware the market's `volumeNum`: it is the final volume including in-game
trading, so as a feature it leaks duration (it "improved" duration MAE by 0.5 min). A liquidity-weighted blend made
no difference either. `odds.parquet` keeps `pm_volume` for reference only.

Features are computed causally (only matches before each game): OpenSkill ratings for teams and
players, team form over the last 20 games, patch-discounted hero win rates, pair synergy and
counter rates, the 7.42 priors from `patch_7.42_priors.json`, roster stability (how many of the five
players were in the team's previous lineup; `dataset.py` keeps slot heroes `sh0..sh9` so players map to
heroes) and per-player hero experience (log games and smoothed win rate on the picked hero, count of players
on a hero they have never played in a pro game; at prediction time heroes are assigned to the roster greedily by
experience). Ablation (Aug-Dec 2026 walk-forward): these two groups improve the tier-2 profile (pooled ensemble log-loss
0.621 -> 0.615, better in four of five months, priced games 0.615 -> 0.612) but are neutral-to-slightly-negative on tier 1
(0.6253 -> 0.6268), so the tier1 profile drops them (`drop` in `PROFILES`) and tier2 keeps them. `DOTA_DROP=ph_,roster_
python model.py evaluate` drops further groups by prefix for ablations. Pre-7.42 games are
down-weighted. Models: LightGBM + logistic regression ensemble for win, quantile LightGBM for
duration (p50; the p10/p90 band is conformally calibrated on the last 20% of training games, so it
really covers ~80%; its ~30 min width is the honest pre-match uncertainty), Poisson LightGBM for kills per minute (log-duration offset), multiplied by the predicted duration;
the kills band comes from the duration band. Kill-rate features: team form in kills/min and kill share,
per-hero running kills/min. Remaining kills error is dominated by duration uncertainty
(with true duration the kills MAE drops from ~12.5 to ~8.7).

Duration point estimates are at their pre-match floor (~9.3 min MAE vs ~9.7 naive median): no feature
set or model variant tested moved it by more than 0.07 min. Better duration needs in-game data or odds.

Polymarket: `odds.py` pages every `dota2-*` event (Gamma API, offset cap 2000, gzip required), links each
to an OpenDota match by team names and date, numbers games by order within the event (OpenDota series_id is
often 0), and takes the last traded price of the "Game N Winner" market before the game's start time
(median 5 min before). Price history comes from data-api.polymarket.com/v2/prices-history (tokenId, start, end,
bucketSeconds); the old clob.polymarket.com endpoint was retired in Dec 2026 (HTTP 410). The final win probability is a
logit blend: 0.5 model + 0.5 market when a price exists. On games with a price the blend beats both the
market alone and the model alone on 3 of 4 monthly folds. `predict --pm` reads the live price.
