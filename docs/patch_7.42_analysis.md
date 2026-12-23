# Dota 2 Patch 7.42 — Prediction-Oriented Analysis

Source: official patch notes (120 pages, read in full). Purpose: derive priors and
features for a pro-match predictor (draft/team -> win prob, duration, total kills).
Everything below is a *hypothesis from the notes*; the first 7.42 pro matches must be
used to confirm or reject each one before it carries weight in the model.

## 1. Regime change: why 7.42 history must be discounted

7.42 is a large patch. It touches the base economy, base hero stats, the map, the
objective schedule, item scaling and ~110 heroes. Treat it as a **regime boundary**:
pre-7.42 matches keep team-strength information but lose most hero-meta information.

Model handling:
- Time-decay weights with an extra multiplicative discount for pre-7.42 games
  (start ~0.3, re-tune once 7.42 sample reaches ~300 pro games).
- Hero-level priors (section 5) used as features and as regularisation targets.
- Hero `rework` flag -> inflate uncertainty on that hero's historical win-rate/synergy stats.

## 2. Global mechanics that shift pace, kills and duration

| Change | Direction for kills | Direction for duration |
|---|---|---|
| Base hero HP 120 -> 200; HP per STR 22 -> 20 | Fewer early kills (everyone +80 HP at lvl 1) | Slightly longer lanes |
| Passive GPM no longer scales with time | Late income lower | Longer late game, slower 6-slot |
| Building/Roshan bounties reduced (T1 LH 110-130 -> 100, per-player 90 -> 75; Rosh 135 -> 125) | Less snowball from objectives | Comebacks a bit easier; longer |
| +50 XP/min passive for all; lvl 30 needs 66600 XP | Supports level faster | Neutral |
| Spell Power Reduction: most magic/pure spells nerfed; spell amp / AoE / cast-range items nerfed (Kaya 10 -> 6%, Octarine CDR 25 -> 20%, Aether Lens 225 -> 200, Shiva/Gleipnir AoE 75 -> 60) | Less burst -> fewer pickoff kills, fewer early teamfight wipes | Longer; right-click carries relatively stronger |
| Item Potency: illusions apply item effects (default 20%; Manta 35%, CK Phantasm 100%, Venge scepter 100%, Spectre Haunt 40%, TB/PL/SD/Ringmaster 25%) | Illusion heroes scale harder | Illusion carries close games faster late |
| Tormentor at 15:00 (was 20:00); drops Greater Horn of Battle (mega wave on all lanes) every death; shard from 2nd death; reflect 35% -> 15% | Fights at 15-20 min around Tormentor | Horn = push window; can shorten games |
| Roshan respawn -1 min per kill (min 5 min) | More late fights | Late game closes faster |
| Glyph: 2 charges, 6-min replenish, no reset on building loss | - | Early defence stronger; sustained pushes after T1 easier |
| Siege creeps every 2.5 min after 30:00; flagbearer every wave after 30:00; no melee creep increase at 30 | - | Stronger lane pressure after 30; fewer 60+ min games |
| Smoke: 4 stock, 330s restock, +25% MS, 50s | More ganks/pickoffs | - |
| Invisibility rune now also grants Disguise (true-sight protection) | More rune-timed ganks | - |
| Dire fountain ~300 units closer to ancient; mid T1/T2 distances equalised | Dire base defence slightly weaker; mid symmetric -> Radiant/Dire bias should shrink | - |
| Twin Gates moved to top/bottom rims; neutral camps home-jungle; 3 new camps, 3 removed | Rotations change; farm patterns reset | - |
| Neutral artifacts: 4 tiers (0/15/30/50 min), pools fixed at game start | T4 artifacts at 50 (was T5 at 60) | Late power spike earlier |

Net pace hypotheses (test on data):
1. **Kills per minute before 15:00 down**, 15-25 min up (Tormentor + smoke), after 30 roughly flat.
2. **Duration variance down**: fewer <25-min stomps (HP + lower tower gold) and fewer 60+ games (siege, Rosh cadence, T4 artifacts at 50).
3. **Radiant/Dire side bias shrinks** (mid symmetry, Dire fountain fix). Keep side as a feature but expect its coefficient to fall.
4. **First Tormentor at 15:00 is a new objective feature**: who takes it correlates with 15-25 min gold swing and the Horn push.

## 3. Item changes that matter for draft evaluation

New: Caduceus (Force + Phylactery), Ristul's Devotion (team lifesteal/spell-lifesteal/damage aura — strong on aura-stacking lineups), Sabatons of Mordiggian (Phase + Armlet), Skypiercer (Halberd upgrade, 25% evasion + 3s disarm with cooldown acceleration near heroes), Starforge (Meteor Hammer + Ult Orb; 15% max HP impact; burn after any disable), Bloodslinger (support grenade), Greater Horn of Battle (Tormentor drop), Quarterstaff back.
Removed: Javelin, Khanda, Helm of the Overlord.

Draft-relevant consequences:
- **Heaven's Halberd is 2400g** (was 3300) — cheap disarm; anti-carry support builds get cheaper. Expect it on offlane/pos4 against right-click cores.
- **Butterfly 5000g**, MKB +55 damage, Mask of Madness 1800g, Abyssal with Dragon Lance — physical carries' timings arrive earlier.
- Spell-amp items nerfed across the board — magic-burst mid heroes lose scaling.
- Spell lifesteal stacks additively (double Voodoo Mask) and Bloodstone 70% — sustain casters (Necro-style) partly offset.
- Illusion items (Manta 35% potency) and on-hit items now work on illusions: Desolator/Skadi/Diffusal/MKB/Maelstrom/Mage Slayer on CK, Naga, PL, TB, Spectre.
- Shadow Blade/Silver Edge MS nerfed; Force/Hurricane push undispellable; Pipe barrier dispellable; Nullifier reduces allied forced movement 60%.

## 4. Hero-level summary (for feature construction)

Strongest buffs / likely meta risers: Chaos Knight (new innate charge + 100% potency phantasms), Clockwerk, Dark Seer, Disruptor, Faceless Void, Lone Druid, Marci, Mars, Medusa, Naga, Phoenix, Razor, Sand King, Tusk, Vengeful Spirit, Venomancer, Void Spirit, Windranger, Bristleback, Beastmaster-with-scepter, Broodmother.

Clear nerfs: Axe, Bounty Hunter, Brewmaster, Centaur, Dawnbreaker, Ember, Enigma, Hoodwink, Invoker, Juggernaut (Swiftslash removed, Blade Fury disarmed), Keeper of the Light, Largo, Lina, Lion, Necrophos, Outworld Destroyer, Rubick, Skywrath, Spirit Breaker, Timbersaw, Witch Doctor.

Reworks (history unreliable): Abaddon, Batrider, Beastmaster, Brewmaster, Chaos Knight, Chen, Death Prophet, Juggernaut, Kez, Leshrac, Luna, Lycan, Medusa, Meepo (now Universal), Nature's Prophet, Nyx, Pugna, Shadow Fiend, Tinker, Undying.

Full per-hero scores are in `patch_7.42_priors.json` (strength delta -2..+2, tempo shift, rework flag, one-line reason).

## 5. Predictor design (the plan for when match data arrives)

Targets:
1. `win` (binary) — Radiant win.
2. `duration_s` (continuous, predict a distribution not a point).
3. `total_kills` (count; both teams, also per-team).

Inputs per match: patch, date, teams, players (account ids), side, pick/ban sequence with order, series context (bo1/3/5, game number, series score), tournament tier, LAN/online; optional: bookmaker closing odds (if available this is the single strongest win feature and the right calibration baseline).

Model stack (ensemble, all gradient-boosted or Bayesian, no deep net until the dataset is large enough):

Win probability
- Team strength: OpenSkill/TrueSkill-through-time ratings with patch-aware decay, plus player-level ratings aggregated (roster changes matter in pro Dota).
- Draft: hero one-hot x side, hero-pair synergy and hero-vs-hero counter factors learned as low-rank embeddings (matrix factorisation on pro + high-MMR pub data), pick-order features, role assignment heuristics, patch prior scores (section 4) as dense features.
- Learner: CatBoost (handles categorical heroes/teams natively) + logistic-regression baseline; isotonic calibration; evaluate by log-loss/Brier against bookmaker odds.

Duration
- LightGBM with quantile objectives (p10/p50/p90) or NGBoost for a full predictive distribution.
- Features: both teams' historical median duration (tempo), draft tempo score (sum of hero tempo shifts, push/split-push heroes, late-game carries), expected closeness (|win_prob - 0.5|), patch pace priors.

Kills
- Negative-binomial regression (or LightGBM with Poisson objective) on kills, with predicted duration as an offset: kills ~ rate(draft, teams) x duration. Separate radiant/dire rate models give per-team kill predictions.
- Features: team kill-rate history, draft "fight-forcing" score (smokes, global ults, pickoff heroes), expected closeness.

Validation: strictly time-ordered walk-forward CV; never random K-fold (leaks team form). Track metrics per patch to see when 7.42 priors should be retired.

## 6. Data needed from you

Minimum per match: match id, date, patch, radiant/dire team ids+names, winner, duration, radiant/dire kills, full pick/ban sequence (hero id, team, order, is_pick), player account ids per slot. Nice to have: series id, game number, tournament name/tier, closing odds, 10-min gold/xp (for diagnostics only; not a pre-match feature).
