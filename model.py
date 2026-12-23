"""Win / duration / kills models for pro Dota 2 matches.

Usage:
  python model.py evaluate
  python model.py train
  python model.py predict --radiant "Team Spirit" --dire "Xtreme Gaming" \
      --r "Chaos Knight,Puck,Mars,Tusk,Lich" --d "Medusa,Storm Spirit,Sand King,Venomancer,Disruptor" \
      [--bo 3] [--game 1] [--first-pick radiant|dire] [--premium] [--league 20208] [--pm | --odds 0.62]
"""
import argparse
import collections
import warnings
import json
import math
import os
import pathlib
import pickle
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from openskill.models import PlackettLuce
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore', 'Mean of empty slice')
ROOT = pathlib.Path(__file__).parent
DATA = ROOT / 'data'
HEROES = {int(k): v['localized_name'] for k, v in json.loads((DATA / 'heroes.json').read_text()).items()}
HERO_IDS = sorted(HEROES)
PRIORS = json.loads((ROOT / 'docs' / 'patch_7.42_priors.json').read_text())['heroes']
PATCH_DISCOUNT = 0.3
PRIOR_N = 5
FORM_N = 20
MIN_DURATION = 600
DUR_LINE = 40
DECAY_DAYS = 180
OLD_PATCH_WEIGHT = 0.6
CURRENT_PATCH = '7.42'
TIER1_MAIN = [r'^The International \d{4}$', r'^Esports World Cup', r'^Riyadh Masters', r'^DreamLeague Season \d+', r'^ESL One ',
              r'^BLAST SLAM [IVX]+$', r'^SLAM [IVX]+$', r'^PGL Wallachia \d{4} Season \d+$', r'^FISSURE Universe', r'^PARI UNIVERSE by FISSURE$',
              r'^(The )?Games of (the )?Future', r'^BetBoom Dacha', r'^Elite League', r'^FISSURE PLAYGROUND \d']
TIER1_QUAL = [r'^The International \d{4} - Regional Qualifier', r'^DreamLeague Season \d+ Qualifiers', r'^ESL One \w+ \d{4} Qualifiers',
              r'^Road To EWC', r'^Road to ENC', r'^PGL Wallachia Season #\d+ \w+ Closed Qualifiers', r'^BLAST Slam [IVX]+ China Qualifier',
              r'PARI Universe by FISSURE Closed Qualifiers', r'Blast Dota Slam [IVX]+ Qualifier']
TIER2 = [r'DreamLeague Division 2', r'^EPL ', r'^European Pro League', r'^EPL World Series', r'^EPL (Masters|Championship)',
         r'ESL [Cc]hallenger', r'^CCT Dota 2', r'Streamers Battle', r'^1win (Series|Essence|Streamers)', r'^Premier Series|^PREMIER SERIES',
         r'^Clavision', r'^FISSURE Special', r'Europa Masters Cup', r'Americas Convergence', r'Predator League', r'Closed Qualifier',
         r'^BetBoom RU Battle', r'Asian Dragon Series', r'^AsiaPro League', r'Prime Series by TechHub', r'Pakistan Dota Masters', r'^NADCL',
         r'Redragon|REDRAGON', r'^EPICENTER CUP', r'European Esports Championship', r'IESF World Esports', r'^Elite League', r'^CIS Battle']
TRAIN_TIERS = {'main'}
PROFILES = {
    'tier1': dict(train={'main'}, rating={'main': 1.0}, test={'main'}, draft_w=0.0, file='model.pkl', drop=('ph_', 'roster_')),
    'tier2': dict(train={'main', 'qual', 'tier2'}, rating={'main': 1.0, 'qual': 1.0, 'tier2': 1.0}, test={'qual', 'tier2'}, draft_w=0.15, file='model_t2.pkl', drop=()),
}
PH_PRIOR_N = 3
PATCH_SIGMA_INFLATE = 1.0
PATCH_MU_SHRINK = 0.0
INACTIVITY_DAYS = 120
INACTIVITY_MU_SHRINK = 0.5
RATING_TIERS = {'main': 1.0}
PUB_PRIOR_N = 200
USE_PUBS = True


def league_tier(name):
    """'main' = tier-1 event, 'qual' = its qualifier, 'tier2' = named tier-2 circuits, 'other' = the rest (tier 3, fixing-prone)."""
    name = name if isinstance(name, str) else ''
    if re.search(r'qualif|road to', name, re.I):
        return 'qual' if any(re.search(x, name, re.I) for x in TIER1_MAIN + TIER1_QUAL) else 'other'
    if any(re.search(x, name, re.I) for x in TIER1_MAIN):
        return 'main'
    if any(re.search(x, name) for x in TIER2):
        return 'tier2'
    return 'other'
CALIB_FRACTION = 0.2


def _counter():
    return [0.0, 0.0]


def _recent():
    return collections.deque(maxlen=FORM_N)


def _counter3():
    return [0.0, 0.0, 0.0]


def pub_weeks(df):
    """Weekly divine+ pub hero totals (fetch.py pubs), each labelled with the pro patch played that week."""
    path = DATA / 'pub_hero_weeks.json'
    if not USE_PUBS or not path.exists():
        return []
    raw = json.loads(path.read_text())
    weeks, patch = [], None
    for wk in sorted(raw):
        start = pd.Timestamp(wk)
        in_week = df.loc[(df['start_time'] >= start) & (df['start_time'] < start + pd.Timedelta(days=7)), 'patch']
        patch = in_week.mode().iloc[0] if len(in_week) else patch
        weeks.append((start, patch, {int(h): v for h, v in raw[wk].items()}))
    return weeks


class State:
    """Everything known before a match, updated causally after it."""

    def __init__(self):
        self.os = PlackettLuce()
        self.team = {}
        self.player = {}
        self.hero = collections.defaultdict(_counter)
        self.pair = collections.defaultdict(_counter)
        self.vs = collections.defaultdict(_counter)
        self.hero_kpm = collections.defaultdict(_counter)
        self.hero_share = collections.defaultdict(_counter)
        self.hero_dur = collections.defaultdict(_counter)
        self.league_dur = collections.defaultdict(_counter)
        self.league_kpm = collections.defaultdict(_counter)
        self.recent = collections.deque(maxlen=300)
        self.form = collections.defaultdict(_recent)
        self.series_games = collections.Counter()
        self.last_roster = {}
        self.last_game = {}
        self.player_hero = collections.defaultdict(_counter)
        self.pub = collections.defaultdict(_counter3)
        self.pub_games = 0.0
        self.patch = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop('os')
        d['team'] = {k: (r.mu, r.sigma) for k, r in self.team.items()}
        d['player'] = {k: (r.mu, r.sigma) for k, r in self.player.items()}
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.__dict__.setdefault('player_hero', collections.defaultdict(_counter))
        self.os = PlackettLuce()
        self.team = {k: self.os.rating(mu=mu, sigma=sigma) for k, (mu, sigma) in d['team'].items()}
        self.player = {k: self.os.rating(mu=mu, sigma=sigma) for k, (mu, sigma) in d['player'].items()}

    def rating(self, table, key):
        if key not in table:
            table[key] = self.os.rating()
        return table[key]

    def on_patch(self, patch):
        if patch != self.patch and self.patch is not None:
            for table in (self.hero, self.pair, self.vs, self.hero_kpm, self.hero_share, self.hero_dur):
                for c in table.values():
                    c[0] *= PATCH_DISCOUNT
                    c[1] *= PATCH_DISCOUNT
            for table in (self.team, self.player):
                self.decay_ratings(table, PATCH_SIGMA_INFLATE, PATCH_MU_SHRINK)
            for c in self.pub.values():
                c[0] *= PATCH_DISCOUNT
                c[1] *= PATCH_DISCOUNT
                c[2] *= PATCH_DISCOUNT
            self.pub_games *= PATCH_DISCOUNT
        self.patch = patch

    def add_pub_week(self, patch, table):
        if patch:
            self.on_patch(patch)
        for h, (picks, wins, dur) in table.items():
            self.pub[h][0] += picks
            self.pub[h][1] += wins
            self.pub[h][2] += dur
        self.pub_games += sum(v[0] for v in table.values()) / 10

    def decay_ratings(self, table, sigma_inflate, mu_shrink):
        """New patch: pull every rating part-way back to the prior (mu toward the default, sigma toward default)."""
        base = self.os.rating()
        for k, r in table.items():
            mu = base.mu + (r.mu - base.mu) * (1 - mu_shrink)
            sigma = min(base.sigma, r.sigma + (base.sigma - r.sigma) * sigma_inflate)
            table[k] = self.os.rating(mu=mu, sigma=sigma)


def logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


MARKET_WEIGHT = 0.5


def rate(c, prior=0.5):
    return (c[0] + PRIOR_N * prior) / (c[1] + PRIOR_N)


GLOBAL_KPM = 1.4
GLOBAL_DUR = 2350.0


def pairs(h):
    return [(min(a, b), max(a, b)) for i, a in enumerate(h) for b in h[i + 1:]]


def series_key(m):
    if m.get('series_id'):
        return m['series_id']
    a, b = sorted((m['radiant_team_id'], m['dire_team_id']))
    return (a, b, pd.Timestamp(m['start_time']).strftime('%Y-%m-%d'))


def team_rating(state, tid, t):
    """Team rating with inactivity decay: after a week away sigma widens (and mu shrinks) toward the prior, fully at INACTIVITY_DAYS."""
    r = state.rating(state.team, tid)
    last = state.last_game.get(tid)
    if INACTIVITY_DAYS and last is not None:
        k = min(1.0, max(0.0, ((t - last).total_seconds() / 86400 - 7) / INACTIVITY_DAYS))
        if k > 0:
            base = state.os.rating()
            r = state.os.rating(mu=r.mu + (base.mu - r.mu) * k * INACTIVITY_MU_SHRINK, sigma=min(base.sigma, r.sigma + (base.sigma - r.sigma) * k))
            state.team[tid] = r
    return r


def form_feats(state, team_id, t, prefix):
    f = state.form[team_id]
    out = {f'{prefix}_n': len(f)}
    if f:
        out[f'{prefix}_wr'] = np.mean([x[0] for x in f])
        out[f'{prefix}_dur'] = np.mean([x[1] for x in f])
        out[f'{prefix}_kills'] = np.mean([x[2] for x in f])
        out[f'{prefix}_tkills'] = np.mean([x[3] for x in f])
        out[f'{prefix}_rest'] = (t - f[-1][4]).total_seconds() / 86400
        out[f'{prefix}_kpm'] = np.mean([x[2] / x[1] * 60 for x in f])
        out[f'{prefix}_tkpm'] = np.mean([x[3] / x[1] * 60 for x in f])
        out[f'{prefix}_share'] = np.mean([x[2] / max(x[3], 1) for x in f])
    else:
        for k in ('wr', 'dur', 'kills', 'tkills', 'rest', 'kpm', 'tkpm', 'share'):
            out[f'{prefix}_{k}'] = np.nan
    return out


def slot_heroes(state, m, side):
    """(account, hero) per player: stored slot heroes when the fetch had them, else heroes assigned greedily by experience."""
    accs = [m.get(f'acc{i}') for i in (range(5) if side == 'r' else range(5, 10))]
    sh = [m.get(f'sh{i}') for i in (range(5) if side == 'r' else range(5, 10))]
    if all(sh) and all(not pd.isna(x) for x in sh):
        return list(zip(accs, sh))
    heroes = [m.get(f'{side}_hero{i}') for i in range(1, 6)]
    if not all(heroes):
        return []
    left, out = list(heroes), []
    for a in accs:
        h = max(left, key=lambda h: state.player_hero[(a, h)][1]) if left else None
        left.remove(h)
        out.append((a, h))
    return out


def player_hero_feats(state, m):
    out = {}
    for side in ('r', 'd'):
        pairs_ = slot_heroes(state, m, side)
        if not pairs_:
            out.update({f'ph_games_{side}': np.nan, f'ph_wr_{side}': np.nan, f'ph_new_{side}': np.nan})
            continue
        c = [state.player_hero[(a, h)] for a, h in pairs_]
        out[f'ph_games_{side}'] = np.mean([math.log1p(x[1]) for x in c])
        out[f'ph_wr_{side}'] = np.mean([(x[0] + PH_PRIOR_N * 0.5) / (x[1] + PH_PRIOR_N) for x in c])
        out[f'ph_new_{side}'] = sum(x[1] == 0 for x in c)
    out['ph_games_diff'] = out['ph_games_r'] - out['ph_games_d']
    out['ph_wr_diff'] = out['ph_wr_r'] - out['ph_wr_d']
    return out


def roster_feats(state, m):
    out = {}
    for side, tid, rng in (('r', m['radiant_team_id'], range(5)), ('d', m['dire_team_id'], range(5, 10))):
        last = state.last_roster.get(tid)
        cur = {m.get(f'acc{i}') for i in rng}
        out[f'roster_same_{side}'] = len(cur & set(last)) if last else np.nan
    out['roster_diff'] = out['roster_same_r'] - out['roster_same_d']
    return out


def pub_feats(state, r, d):
    def wr(h):
        c = state.pub[h]
        return (c[1] + PUB_PRIOR_N * 0.5) / (c[0] + PUB_PRIOR_N)

    def pick(h):
        return state.pub[h][0] / max(state.pub_games, 1.0)

    def dur(h):
        c = state.pub[h]
        return (c[2] + PUB_PRIOR_N * GLOBAL_DUR) / (c[0] + PUB_PRIOR_N)

    out = {'pub_games': state.pub_games}
    if not r or not d or not state.pub_games:
        out.update({'pub_wr_r': 0.5, 'pub_wr_d': 0.5, 'pub_wr_diff': 0.0, 'pub_pick_r': 0.1, 'pub_pick_d': 0.1,
                    'pub_dur_r': GLOBAL_DUR, 'pub_dur_d': GLOBAL_DUR, 'pub_dur_mean': GLOBAL_DUR})
        return out
    out['pub_wr_r'] = np.mean([wr(h) for h in r])
    out['pub_wr_d'] = np.mean([wr(h) for h in d])
    out['pub_wr_diff'] = out['pub_wr_r'] - out['pub_wr_d']
    out['pub_pick_r'] = np.mean([pick(h) for h in r])
    out['pub_pick_d'] = np.mean([pick(h) for h in d])
    out['pub_dur_r'] = np.mean([dur(h) for h in r])
    out['pub_dur_d'] = np.mean([dur(h) for h in d])
    out['pub_dur_mean'] = (out['pub_dur_r'] + out['pub_dur_d']) / 2
    return out


def neutral_hero_feats(state):
    games = np.mean([c[1] for c in state.hero.values()]) if state.hero else 0.0
    out = {'hero_wr_r': 0.5, 'hero_wr_d': 0.5, 'syn_r': 0.5, 'syn_d': 0.5, 'counter': 0.5,
           'hero_kpm_r': GLOBAL_KPM, 'hero_kpm_d': GLOBAL_KPM, 'hero_share_r': 0.5, 'hero_share_d': 0.5,
           'hero_dur_r': GLOBAL_DUR, 'hero_dur_d': GLOBAL_DUR, 'hero_games_r': games, 'hero_games_d': games,
           'prior_r': 0, 'prior_d': 0, 'rework_r': 0, 'rework_d': 0, 'late_r': 0, 'late_d': 0, 'early_r': 0, 'early_d': 0,
           'hero_wr_diff': 0.0, 'syn_diff': 0.0, 'prior_diff': 0}
    for h in HERO_IDS:
        out[f'h_{h}'] = 0
    return out


def hero_feats(state, r, d):
    if not r or not d:
        return neutral_hero_feats(state)
    pr = [PRIORS.get(HEROES[h], {}) for h in r]
    pd_ = [PRIORS.get(HEROES[h], {}) for h in d]
    out = {
        'hero_wr_r': np.mean([rate(state.hero[h]) for h in r]),
        'hero_wr_d': np.mean([rate(state.hero[h]) for h in d]),
        'syn_r': np.mean([rate(state.pair[p]) for p in pairs(r)]),
        'syn_d': np.mean([rate(state.pair[p]) for p in pairs(d)]),
        'counter': np.mean([rate(state.vs[(a, b)]) for a in r for b in d]),
        'hero_kpm_r': np.mean([rate(state.hero_kpm[h], GLOBAL_KPM) for h in r]),
        'hero_kpm_d': np.mean([rate(state.hero_kpm[h], GLOBAL_KPM) for h in d]),
        'hero_share_r': np.mean([rate(state.hero_share[h]) for h in r]),
        'hero_share_d': np.mean([rate(state.hero_share[h]) for h in d]),
        'hero_dur_r': np.mean([rate(state.hero_dur[h], GLOBAL_DUR) for h in r]),
        'hero_dur_d': np.mean([rate(state.hero_dur[h], GLOBAL_DUR) for h in d]),
        'hero_games_r': np.mean([state.hero[h][1] for h in r]),
        'hero_games_d': np.mean([state.hero[h][1] for h in d]),
        'prior_r': sum(p.get('strength', 0) for p in pr),
        'prior_d': sum(p.get('strength', 0) for p in pd_),
        'rework_r': sum(p.get('rework', False) for p in pr),
        'rework_d': sum(p.get('rework', False) for p in pd_),
        'late_r': sum(p.get('tempo') == 'late' for p in pr),
        'late_d': sum(p.get('tempo') == 'late' for p in pd_),
        'early_r': sum(p.get('tempo') == 'early' for p in pr),
        'early_d': sum(p.get('tempo') == 'early' for p in pd_),
    }
    out['hero_wr_diff'] = out['hero_wr_r'] - out['hero_wr_d']
    out['syn_diff'] = out['syn_r'] - out['syn_d']
    out['prior_diff'] = out['prior_r'] - out['prior_d']
    for h in HERO_IDS:
        out[f'h_{h}'] = (1 if h in r else 0) - (1 if h in d else 0)
    return out


def features(state, m):
    r = [m[f'r_hero{i}'] for i in range(1, 6) if m.get(f'r_hero{i}')]
    d = [m[f'd_hero{i}'] for i in range(1, 6) if m.get(f'd_hero{i}')]
    rt, dt = team_rating(state, m['radiant_team_id'], m['start_time']), team_rating(state, m['dire_team_id'], m['start_time'])
    rp = [state.rating(state.player, m[f'acc{i}']) for i in range(5)]
    dp = [state.rating(state.player, m[f'acc{i}']) for i in range(5, 10)]
    out = {
        'team_mu_r': rt.mu, 'team_mu_d': dt.mu, 'team_sigma_r': rt.sigma, 'team_sigma_d': dt.sigma,
        'team_mu_diff': rt.mu - dt.mu,
        'os_win': state.os.predict_win([[rt], [dt]])[0],
        'player_mu_r': np.mean([p.mu for p in rp]), 'player_mu_d': np.mean([p.mu for p in dp]),
        'player_sigma_r': np.mean([p.sigma for p in rp]), 'player_sigma_d': np.mean([p.sigma for p in dp]),
        'player_os_win': state.os.predict_win([rp, dp])[0],
        'series_type': m['series_type'] or 0,
        'game_no': state.series_games[series_key(m)] + 1,
        'first_pick_radiant': int(bool(m['first_pick_radiant'])),
        'premium': int(m.get('league_tier', 'main') == 'main'),
        'tier2': int(m.get('league_tier', 'main') == 'tier2'),
        'is_current_patch': int(m['patch'] == CURRENT_PATCH),
    }
    out['player_mu_diff'] = out['player_mu_r'] - out['player_mu_d']
    pm = m.get('pm_prob')
    pm = float(pm) if pm is not None and not pd.isna(pm) else np.nan
    pms = m.get('pm_series_prob')
    pms = float(pms) if pms is not None and not pd.isna(pms) else np.nan
    out['pm_logit'] = logit(pm)
    out['pm_has'] = int(not np.isnan(pm))
    out['pm_closeness'] = abs(pm - 0.5)
    out['pm_series_logit'] = logit(pms)
    out['closeness'] = abs(out['os_win'] - 0.5)
    out['player_closeness'] = abs(out['player_os_win'] - 0.5)
    out['league_dur'] = rate(state.league_dur[m['leagueid']], GLOBAL_DUR)
    out['league_kpm'] = rate(state.league_kpm[m['leagueid']], GLOBAL_KPM)
    out['league_games'] = state.league_dur[m['leagueid']][1]
    out['global_dur'] = np.mean([x[0] for x in state.recent]) if state.recent else GLOBAL_DUR
    out['global_kpm'] = np.mean([x[1] for x in state.recent]) if state.recent else GLOBAL_KPM
    out.update(form_feats(state, m['radiant_team_id'], m['start_time'], 'form_r'))
    out.update(form_feats(state, m['dire_team_id'], m['start_time'], 'form_d'))
    out['form_wr_diff'] = out['form_r_wr'] - out['form_d_wr']
    out['form_dur_mean'] = np.nanmean([out['form_r_dur'], out['form_d_dur']])
    out['form_tkills_mean'] = np.nanmean([out['form_r_tkills'], out['form_d_tkills']])
    out['form_tkpm_mean'] = np.nanmean([out['form_r_tkpm'], out['form_d_tkpm']])
    out['form_kpm_diff'] = out['form_r_kpm'] - out['form_d_kpm']
    out.update(hero_feats(state, r, d))
    out.update(pub_feats(state, r, d))
    out.update(roster_feats(state, m))
    out.update(player_hero_feats(state, m))
    return out


def update_ratings(state, m, w=1.0):
    """OpenSkill team and player updates for one game, applied at weight w (0 = ignore, 1 = full update)."""
    if w <= 0:
        return
    ranks = [0, 1] if m['radiant_win'] else [1, 0]
    t, rid, did = m['start_time'], m['radiant_team_id'], m['dire_team_id']
    rt, dt = team_rating(state, rid, t), team_rating(state, did, t)
    rk, dk = [m[f'acc{i}'] for i in range(5)], [m[f'acc{i}'] for i in range(5, 10)]
    old = [rt, dt] + [state.rating(state.player, k) for k in rk + dk]
    [[nr], [nd]] = state.os.rate([[rt], [dt]], ranks=ranks)
    rp, dp = state.os.rate([[state.player[k] for k in rk], [state.player[k] for k in dk]], ranks=ranks)
    new = [nr, nd] + rp + dp
    mixed = [o if w >= 1 else state.os.rating(mu=o.mu + (n.mu - o.mu) * w, sigma=o.sigma + (n.sigma - o.sigma) * w) for o, n in zip(old, new)]
    mixed = new if w >= 1 else mixed
    state.team[rid], state.team[did] = mixed[0], mixed[1]
    for k, p in zip(rk + dk, mixed[2:]):
        state.player[k] = p
    state.last_game[rid] = state.last_game[did] = t
    state.last_roster[rid], state.last_roster[did] = rk, dk


def update(state, m):
    r = [m[f'r_hero{i}'] for i in range(1, 6)]
    d = [m[f'd_hero{i}'] for i in range(1, 6)]
    rw = bool(m['radiant_win'])
    update_ratings(state, m, 1.0)
    for h in r:
        state.hero[h][0] += rw
        state.hero[h][1] += 1
    for h in d:
        state.hero[h][0] += not rw
        state.hero[h][1] += 1
    kpm = m['total_kills'] / m['duration'] * 60
    state.league_dur[m['leagueid']][0] += m['duration']
    state.league_dur[m['leagueid']][1] += 1
    state.league_kpm[m['leagueid']][0] += kpm
    state.league_kpm[m['leagueid']][1] += 1
    state.recent.append((m['duration'], kpm))
    for h in r + d:
        state.hero_dur[h][0] += m['duration']
        state.hero_dur[h][1] += 1
    for h, share in [(h, m['radiant_kills']) for h in r] + [(h, m['dire_kills']) for h in d]:
        state.hero_kpm[h][0] += kpm
        state.hero_kpm[h][1] += 1
        state.hero_share[h][0] += share / max(m['total_kills'], 1)
        state.hero_share[h][1] += 1
    for p in pairs(r):
        state.pair[p][0] += rw
        state.pair[p][1] += 1
    for p in pairs(d):
        state.pair[p][0] += not rw
        state.pair[p][1] += 1
    for a in r:
        for b in d:
            state.vs[(a, b)][0] += rw
            state.vs[(a, b)][1] += 1
            state.vs[(b, a)][0] += not rw
            state.vs[(b, a)][1] += 1
    for side, won in (('r', rw), ('d', not rw)):
        for a, h in slot_heroes(state, m, side):
            state.player_hero[(a, h)][0] += won
            state.player_hero[(a, h)][1] += 1
    t = m['start_time']
    state.form[m['radiant_team_id']].append((rw, m['duration'], m['radiant_kills'], m['total_kills'], t))
    state.form[m['dire_team_id']].append((not rw, m['duration'], m['dire_kills'], m['total_kills'], t))
    state.series_games[series_key(m)] += 1


def load(tiers=None):
    df = pd.read_parquet(DATA / 'matches.parquet')
    df['league_tier'] = df['league_name'].map(league_tier)
    df = df[df['league_tier'].isin(tiers or TRAIN_TIERS)]
    df = df[df['duration'] >= MIN_DURATION].sort_values(['start_time', 'match_id']).reset_index(drop=True)
    odds_path = DATA / 'odds.parquet'
    if odds_path.exists():
        odds = pd.read_parquet(odds_path)
        df = df.merge(odds[[c for c in ('match_id', 'pm_prob', 'pm_series_prob') if c in odds]], on='match_id', how='left')
    for c in ('pm_prob', 'pm_series_prob'):
        if c not in df:
            df[c] = np.nan
    for c in ('radiant_team_id', 'dire_team_id', 'series_id'):
        df[c] = df[c].fillna(0).astype(int)
    for i in range(10):
        df[f'acc{i}'] = df[f'acc{i}'].fillna(0).astype(int)
    return df


def build_features(df, rating_tiers=None, drop=None):
    """Features for df (training-tier games). Team/player ratings are replayed over every tier in rating_tiers, with
    non-training games applying a partial (weighted) rating update; everything else (form, hero stats) sees df only."""
    rating_tiers = rating_tiers or RATING_TIERS
    drop = PROFILES['tier1']['drop'] if drop is None else tuple(drop)
    state = State()
    rows = []
    weeks = pub_weeks(df)
    extra_tiers = set(rating_tiers) - set(df['league_tier'])
    extra = load(tiers=extra_tiers) if extra_tiers else df.iloc[0:0]
    extra = extra[~extra['match_id'].isin(df['match_id'])]
    train_ids = set(df['match_id'])
    for m in pd.concat([df, extra]).sort_values(['start_time', 'match_id']).to_dict('records'):
        while weeks and weeks[0][0] <= m['start_time']:
            state.add_pub_week(*weeks.pop(0)[1:])
        state.on_patch(m['patch'])
        if m['match_id'] in train_ids:
            rows.append(features(state, m))
            update(state, m)
        else:
            update_ratings(state, m, rating_tiers.get(m['league_tier'], 0.0))
    X = pd.DataFrame(rows, index=df.index)
    drop = drop + tuple(x for x in os.environ.get('DOTA_DROP', '').split(',') if x)
    return (X.drop(columns=[c for c in X.columns if c.startswith(drop)]) if drop else X), state


def weights(df, t_end):
    age = (t_end - df['start_time']).dt.total_seconds() / 86400
    w = np.exp(-age / DECAY_DAYS)
    return w * np.where(df['patch'] == CURRENT_PATCH, 1.0, OLD_PATCH_WEIGHT)


LGB_WIN = dict(objective='binary', learning_rate=0.03, n_estimators=400, num_leaves=15, min_child_samples=40,
               feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1)
LGB_REG = dict(learning_rate=0.03, n_estimators=400, num_leaves=15, min_child_samples=40,
               feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1)
LGB_RATE = dict(LGB_REG, num_leaves=7, n_estimators=600, min_child_samples=80)


class Models:
    def fit(self, X, df, w, draft_w=0.0):
        y = df['radiant_win'].astype(int).values
        self.cols = list(X.columns)
        self.draft_w = draft_w
        self.win_lgb = lgb.LGBMClassifier(**LGB_WIN).fit(X, y, sample_weight=w)
        self.win_lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                    LogisticRegression(C=0.05, max_iter=2000)).fit(X, y, logisticregression__sample_weight=w)
        Xd = X[self.draft_cols(X)]
        self.draft_lgb = lgb.LGBMClassifier(**LGB_WIN).fit(Xd, y, sample_weight=w)
        self.draft_lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                      LogisticRegression(C=0.05, max_iter=2000)).fit(Xd, y, logisticregression__sample_weight=w)
        X = X[self.reg_cols(X)]
        dur = df['duration'].values
        self.dur = {0.5: lgb.LGBMRegressor(objective='quantile', alpha=0.5, **LGB_REG).fit(X, dur, sample_weight=w)}
        n_cal = int(len(X) * CALIB_FRACTION)
        fit, cal = slice(0, len(X) - n_cal), slice(len(X) - n_cal, len(X))
        for q in (0.1, 0.9):
            self.dur[q] = lgb.LGBMRegressor(objective='quantile', alpha=q, **LGB_REG).fit(X.iloc[fit], dur[fit], sample_weight=w[fit])
        scores = np.maximum(self.dur[0.1].predict(X.iloc[cal]) - dur[cal], dur[cal] - self.dur[0.9].predict(X.iloc[cal]))
        self.dur_q = np.quantile(scores, min(1.0, np.ceil((n_cal + 1) * 0.8) / n_cal))
        lo, hi = self.dur[0.1].predict(X.iloc[cal]) - self.dur_q, self.dur[0.9].predict(X.iloc[cal]) + self.dur_q
        p50 = lgb.LGBMRegressor(objective='quantile', alpha=0.5, **LGB_REG).fit(X.iloc[fit], dur[fit], sample_weight=w[fit]).predict(X.iloc[cal])
        res = (dur[cal] - p50) / np.maximum(hi - lo, 60)
        self.dur_res = np.sort(res - np.median(res))
        offset = np.log(df['duration'] / 60)
        self.kills = {t: lgb.LGBMRegressor(objective='poisson', **LGB_RATE).fit(X, df[t], sample_weight=w, init_score=offset)
                      for t in ('total_kills', 'radiant_kills', 'dire_kills')}
        return self

    def p_over(self, out, minutes):
        z = (minutes * 60 - out['dur_p50'].values) / np.maximum(out['dur_p90'].values - out['dur_p10'].values, 60)
        return 1 - np.searchsorted(self.dur_res, z, side='right') / len(self.dur_res)

    DRAFT_PREFIXES = ('hero_', 'h_', 'syn_', 'counter', 'prior_', 'rework_', 'late_', 'early_', 'pub_', 'ph_', 'first_pick_radiant')

    @classmethod
    def draft_cols(cls, X):
        """Draft-only view: hero, pair, counter, pub and player-hero features, no ratings or form."""
        return [c for c in X.columns if c.startswith(cls.DRAFT_PREFIXES)]

    @staticmethod
    def reg_cols(X):
        """Duration and kills models skip the pub features: they only helped the win model on walk-forward folds."""
        return [c for c in X.columns if not c.startswith('pub_')]

    def predict(self, X):
        X = X[self.cols]
        p_lgb = self.win_lgb.predict_proba(X)[:, 1]
        p_lr = self.win_lr.predict_proba(X)[:, 1]
        Xd = X[self.draft_cols(X)]
        p_draft = (self.draft_lgb.predict_proba(Xd)[:, 1] + self.draft_lr.predict_proba(Xd)[:, 1]) / 2
        out = pd.DataFrame({'p_lgb': p_lgb, 'p_lr': p_lr, 'p_draft': p_draft}, index=X.index)
        dw = getattr(self, 'draft_w', 0.0)
        out['p_model'] = sigmoid((1 - dw) * logit((p_lgb + p_lr) / 2) + dw * logit(p_draft))
        pm_logit = X['pm_logit'].values
        blend = sigmoid((1 - MARKET_WEIGHT) * logit(out['p_model'].values) + MARKET_WEIGHT * np.nan_to_num(pm_logit))
        out['p_win'] = np.where(np.isnan(pm_logit), out['p_model'], blend)
        X = X[self.reg_cols(X)]
        out['dur_p50'] = self.dur[0.5].predict(X)
        out['dur_p10'] = np.maximum(self.dur[0.1].predict(X) - self.dur_q, MIN_DURATION)
        out['dur_p90'] = self.dur[0.9].predict(X) + self.dur_q
        out['dur_over'] = self.p_over(out, DUR_LINE)
        for t, mdl in self.kills.items():
            rate = np.exp(mdl.predict(X, raw_score=True))
            out[f'rate_{t}'] = rate
            out[f'pred_{t}'] = rate * out['dur_p50'] / 60
            out[f'lo_{t}'] = rate * out['dur_p10'] / 60
            out[f'hi_{t}'] = rate * out['dur_p90'] / 60
        return out


def metrics(df, pred, train_df):
    y = df['radiant_win'].astype(int).values
    base_p = train_df['radiant_win'].mean()
    out = {'n': len(df)}
    for name, p in (('ens', pred['p_win']), ('model', pred['p_model']), ('lgb', pred['p_lgb']), ('lr', pred['p_lr']),
                    ('draft', pred['p_draft']), ('openskill', df['os_win']), ('const', np.full(len(df), base_p))):
        p = np.clip(np.asarray(p, dtype=float), 0.02, 0.98)
        out[f'll_{name}'] = log_loss(y, p)
        out[f'acc_{name}'] = ((p > 0.5) == y).mean()
    out['brier_ens'] = brier_score_loss(y, np.clip(pred['p_win'], 0.02, 0.98))
    has = df['pm_prob'].notna().values
    out['n_odds'] = int(has.sum())
    if has.sum() >= 10:
        yo = y[has]
        for name, p in (('market', df['pm_prob'].values[has]), ('model', pred['p_model'].values[has]), ('ens', pred['p_win'].values[has])):
            p = np.clip(np.asarray(p, dtype=float), 0.02, 0.98)
            out[f'llo_{name}'] = log_loss(yo, p)
            out[f'acco_{name}'] = ((p > 0.5) == yo).mean()
    out['dur_mae'] = mean_absolute_error(df['duration'], pred['dur_p50']) / 60
    out['dur_mae_base'] = mean_absolute_error(df['duration'], np.full(len(df), train_df['duration'].median())) / 60
    out['dur_cover80'] = ((df['duration'] >= pred['dur_p10']) & (df['duration'] <= pred['dur_p90'])).mean()
    over = (df['duration'] > DUR_LINE * 60).astype(float).values
    out['over_rate'], out['over_pred'] = over.mean(), pred['dur_over'].mean()
    out['over_brier'] = np.mean((pred['dur_over'].values - over) ** 2)
    out['over_brier_base'] = np.mean(((train_df['duration'] > DUR_LINE * 60).mean() - over) ** 2)
    out['kills_mae'] = mean_absolute_error(df['total_kills'], pred['pred_total_kills'])
    kpm = df['total_kills'] / df['duration'] * 60
    out['kpm_mae'] = mean_absolute_error(kpm, pred['rate_total_kills'])
    out['kpm_mae_base'] = mean_absolute_error(kpm, np.full(len(df), (train_df['total_kills'] / train_df['duration'] * 60).mean()))
    out['kills_cover80'] = ((df['total_kills'] >= pred['lo_total_kills']) & (df['total_kills'] <= pred['hi_total_kills'])).mean()
    out['kills_mae_base'] = mean_absolute_error(df['total_kills'], np.full(len(df), train_df['total_kills'].mean()))
    out['team_kills_mae'] = (mean_absolute_error(df['radiant_kills'], pred['pred_radiant_kills'])
                             + mean_absolute_error(df['dire_kills'], pred['pred_dire_kills'])) / 2
    return out


def evaluate(profile='tier1'):
    prof = PROFILES[profile]
    df = load(prof['train'])
    X, _ = build_features(df, prof['rating'], prof['drop'])
    df['os_win'] = X['os_win']
    target = df['league_tier'].isin(prof['test']).values
    folds = []
    cuts = pd.to_datetime(['2026-08-01', '2026-09-01', '2026-10-01', '2026-11-01', '2026-12-01', '2027-01-01'])
    for a, b in zip(cuts[:-1], cuts[1:]):
        folds.append((str(a.date()), (df['start_time'] < a).values, ((df['start_time'] >= a) & (df['start_time'] < b)).values & target))
    first_742 = df.loc[df['patch'] == CURRENT_PATCH, 'start_time'].min()
    folds.append(('7.42 all', (df['start_time'] < first_742).values, (df['patch'] == CURRENT_PATCH).values & target))
    slam_start = df.loc[df['leagueid'] == 20208, 'start_time'].min()
    folds.append(('BLAST Slam IX', (df['start_time'] < slam_start).values, (df['leagueid'] == 20208).values & target))
    rows, sweep = [], []
    for name, tr, te in folds:
        if te.sum() == 0:
            continue
        w = weights(df[tr], df.loc[tr, 'start_time'].max())
        mdl = Models().fit(X[tr], df[tr], w.values, prof['draft_w'])
        pred = mdl.predict(X[te])
        rows.append({'fold': name, **metrics(df[te], pred, df[tr])})
        for dw in (0.0, 0.15, 0.3, 0.5):
            mdl.draft_w = dw
            m = metrics(df[te], mdl.predict(X[te]), df[tr])
            sweep.append({'fold': name, 'draft_w': dw, 'n': m['n'], 'll_model': m['ll_model'], 'acc_model': m['acc_model'], 'll_ens': m['ll_ens']})
    res = pd.DataFrame(rows).set_index('fold')
    pd.set_option('display.width', 250)
    print(f'profile {profile}: train {sorted(prof["train"])}, test {sorted(prof["test"])}, draft_w {prof["draft_w"]}')
    print(res[['n', 'll_ens', 'll_model', 'll_lgb', 'll_lr', 'll_draft', 'll_openskill', 'll_const', 'acc_ens', 'acc_draft', 'acc_openskill', 'brier_ens']].round(3).to_string())
    sw = pd.DataFrame(sweep)
    print('draft weight sweep (ll_model):')
    print(sw.pivot(index='fold', columns='draft_w', values='ll_model').round(4).to_string())
    print('pooled by draft_w:', sw.groupby('draft_w').apply(lambda g: np.average(g['ll_model'], weights=g['n'])).round(4).to_dict())
    odds_cols = [c for c in ('n_odds', 'llo_market', 'llo_model', 'llo_ens', 'acco_market', 'acco_model', 'acco_ens') if c in res]
    if 'llo_market' in res:
        print(res[odds_cols].round(3).to_string())
    print(res[['n', 'dur_mae', 'dur_mae_base', 'dur_cover80', 'kills_mae', 'kills_mae_base', 'kills_cover80', 'kpm_mae', 'kpm_mae_base', 'team_kills_mae']].round(2).to_string())
    res.to_csv(DATA / ('evaluation.csv' if profile == 'tier1' else f'evaluation_{profile}.csv'))
    return res


def train(profile='tier1'):
    prof = PROFILES[profile]
    df = load(prof['train'])
    X, state = build_features(df, prof['rating'], prof['drop'])
    mdl = Models().fit(X, df, weights(df, df['start_time'].max()).values, prof['draft_w'])
    imp = pd.Series(mdl.win_lgb.feature_importances_, index=X.columns).sort_values(ascending=False)
    print('top win features:\n', imp.head(15).to_string())
    teams = {t['team_id']: t['name'] for t in json.loads((DATA / 'teams.json').read_text())}
    pickle.dump({'models': mdl, 'state': state, 'teams': teams, 'as_of': df['start_time'].max(), 'profile': profile}, open(DATA / prof['file'], 'wb'))
    print(f'saved data/{prof["file"]} as of', df['start_time'].max())


def find_team(teams, state, name):
    """Substring match on team name; prefers an exact name, then the entry that played most recently (OpenDota keeps
    duplicate/empty ids for the same org)."""
    name_l = name.lower()
    hits = [(tid, n) for tid, n in teams.items() if n and name_l in n.lower()]
    if not hits:
        raise ValueError(f'team not found: {name}')
    played = [h for h in hits if h[0] in state.last_game]
    hits = played or hits
    exact = [h for h in hits if h[1].lower() == name_l]
    if exact:
        hits = exact
    last = lambda tid: state.last_game.get(tid, pd.Timestamp.min)
    hits.sort(key=lambda x: (-last(x[0]).value, len(x[1])))
    return hits[0]


def find_hero(name):
    name_l = name.strip().lower()
    for hid, n in HEROES.items():
        if n.lower() == name_l:
            return hid
    for hid, n in HEROES.items():
        if name_l in n.lower():
            return hid
    raise ValueError(f'hero not found: {name}')


def load_bundle(profile='tier1'):
    return pickle.load(open(DATA / PROFILES[profile]['file'], 'rb'))


def predict_match(bundle, radiant, dire, r_heroes, d_heroes, bo=3, game=1, first_pick='radiant',
                  premium=False, league=0, odds=None, pm=False, tier=None):
    """All three predictions for one game. Heroes are names in pick order; odds is the market P(Radiant)."""
    state, teams, mdl = bundle['state'], bundle['teams'], bundle['models']
    rid, rname = find_team(teams, state, radiant)
    did, dname = find_team(teams, state, dire)
    r = [find_hero(h) for h in r_heroes if h and h.strip()]
    d = [find_hero(h) for h in d_heroes if h and h.strip()]
    pre_draft = not r and not d
    if not pre_draft and (len(r) != 5 or len(d) != 5 or len(set(r + d)) != 10):
        raise ValueError('need 5 distinct heroes per side, or leave all hero fields empty for a pre-draft prediction')
    m = {
        'radiant_team_id': rid, 'dire_team_id': did, 'series_type': {1: 0, 2: 1, 3: 1, 5: 2}[int(bo)],
        'series_id': 0, 'first_pick_radiant': first_pick == 'radiant', 'tier': 'premium' if premium else 'professional',
        'patch': CURRENT_PATCH, 'start_time': pd.Timestamp.now('UTC').tz_localize(None), 'leagueid': int(league or 0),
        'league_tier': tier or ('main' if premium else ('tier2' if bundle.get('profile') == 'tier2' else 'qual')),
        'pm_prob': odds, 'pm_series_prob': None,
    }
    for i in range(1, 6):
        m[f'r_hero{i}'], m[f'd_hero{i}'] = (r[i - 1], d[i - 1]) if not pre_draft else (None, None)
    for i, k in enumerate(roster(state, rid) + roster(state, did)):
        m[f'acc{i}'] = k
    src = None
    if pm:
        m['pm_prob'], m['pm_series_prob'], src = live_market(rname, dname, int(game))
    f = features(state, m)
    f['game_no'] = int(game)
    p = mdl.predict(pd.DataFrame([f])).iloc[0]
    market = m['pm_prob'] if m.get('pm_prob') is not None and not pd.isna(m.get('pm_prob')) else None
    return {
        'radiant': rname, 'dire': dname, 'as_of': f'{bundle["as_of"]:%Y-%m-%d}', 'pre_draft': pre_draft,
        'r_heroes': [HEROES[h] for h in r], 'd_heroes': [HEROES[h] for h in d],
        'market': market, 'market_source': src,
        'p_win': float(p.p_win), 'p_model': float(p.p_model), 'p_lgb': float(p.p_lgb), 'p_lr': float(p.p_lr), 'p_ratings': float(f['os_win']),
        'p_draft': float(p.p_draft),
        'dur_p50': float(p.dur_p50) / 60, 'dur_p10': float(p.dur_p10) / 60, 'dur_p90': float(p.dur_p90) / 60, 'dur_over': float(p.dur_over),
        'kills': float(p.pred_total_kills), 'kills_lo': float(p.lo_total_kills), 'kills_hi': float(p.hi_total_kills),
        'kills_rate': float(p.rate_total_kills), 'kills_radiant': float(p.pred_radiant_kills), 'kills_dire': float(p.pred_dire_kills),
        'team_mu': {rname: float(state.team[rid].mu), dname: float(state.team[did].mu)},
        '_features': f,
    }


def predict(args):
    o = predict_match(load_bundle(args.profile), args.radiant, args.dire, args.r.split(','), args.d.split(','), args.bo, args.game,
                      args.first_pick, args.premium, args.league, args.odds, args.pm)
    if o['market_source']:
        print(f'Polymarket: {o["market_source"]}')
    print(f'{o["radiant"]} (Radiant) vs {o["dire"]} (Dire)   model as of {o["as_of"]}')
    print(f'Radiant: {", ".join(o["r_heroes"])}')
    print(f'Dire:    {", ".join(o["d_heroes"])}')
    market = f'market {o["market"]:.1%}, ' if o['market'] is not None else ''
    print(f'win prob Radiant {o["p_win"]:.1%}  ({market}model {o["p_model"]:.1%}: draft+form {o["p_lgb"]:.1%}, linear {o["p_lr"]:.1%}, '
          f'draft only {o["p_draft"]:.1%}, ratings only {o["p_ratings"]:.1%})')
    print(f'duration median {o["dur_p50"]:.1f} min  (80% band {o["dur_p10"]:.0f}-{o["dur_p90"]:.0f})  over {DUR_LINE}: {o["dur_over"]:.0%}')
    print(f'kills total {o["kills"]:.1f}  (80% band {o["kills_lo"]:.0f}-{o["kills_hi"]:.0f}, {o["kills_rate"]:.2f}/min)  '
          f'radiant {o["kills_radiant"]:.1f}  dire {o["kills_dire"]:.1f}')


def live_market(rname, dname, game_no):
    import odds
    events = odds.get_json(f'{odds.GAMMA}/events?tag_slug=dota-2&limit=100&closed=false&order=startDate&ascending=false')
    for e in events:
        ms = odds.game_markets(e)
        if not ms:
            continue
        outs = json.loads(ms[0][1].get('outcomes') or '[]')
        if len(outs) != 2:
            continue
        rr = odds.same_team(outs[0], rname) and odds.same_team(outs[1], dname)
        dd = odds.same_team(outs[0], dname) and odds.same_team(outs[1], rname)
        if not (rr or dd):
            continue
        idx = 0 if rr else 1
        game_p = series_p = np.nan
        for g, mk in ms:
            prices = json.loads(mk.get('outcomePrices') or '[]')
            if len(prices) != 2:
                continue
            p = float(prices[idx])
            if g == game_no:
                game_p = p
            elif g == 0:
                series_p = p
        return game_p, series_p, f'{e["title"]} game {game_no} price {game_p:.3f}, series {series_p:.3f}'
    return np.nan, np.nan, 'no open market found for these teams'


def roster(state, team_id):
    return state.last_roster.get(team_id, [0] * 5)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('evaluate', 'train', 'predict'):
        sub.add_parser(name).add_argument('--profile', default='tier1', choices=list(PROFILES))
    p = sub.choices['predict']
    p.add_argument('--radiant', required=True)
    p.add_argument('--dire', required=True)
    p.add_argument('--r', default='', help='5 radiant heroes, comma separated, pick order (empty = pre-draft)')
    p.add_argument('--d', default='', help='5 dire heroes, comma separated, pick order (empty = pre-draft)')
    p.add_argument('--bo', type=int, default=3, choices=[1, 3, 5])
    p.add_argument('--game', type=int, default=1)
    p.add_argument('--first-pick', default='radiant', choices=['radiant', 'dire'])
    p.add_argument('--premium', action='store_true')
    p.add_argument('--league', type=int, default=0, help='OpenDota league id, e.g. 20208 for BLAST Slam IX')
    p.add_argument('--odds', type=float, default=None, help='market probability for Radiant (0-1), e.g. Polymarket price')
    p.add_argument('--pm', action='store_true', help='fetch the live Polymarket price for this game')
    a = ap.parse_args()
    import model as _m
    {'evaluate': lambda: _m.evaluate(a.profile), 'train': lambda: _m.train(a.profile), 'predict': lambda: _m.predict(a)}[a.cmd]()
