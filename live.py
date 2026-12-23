"""In-game updates: re-predict win, duration and kills from the state at minute t.

  python live.py evaluate                 # walk-forward, metrics by game minute -> data/live_evaluation.csv
  python live.py train                    # -> data/live_model.pkl
  python live.py feed --radiant "Team Liquid" --dire PARIVISION   # current state from OpenDota's live list
  python live.py predict --radiant ... --dire ... --r ... --d ... --minute 20 --gold 3500 --kills 12,7 --towers 2,4

Training data: data/pro_live.json from `fetch.py live` (per-minute gold/xp advantage, building kills, Roshan,
kill times). Each tier-1 game yields one row per checkpoint minute; the models see the pre-match features plus
the live state and predict the winner, the remaining duration (quantile + conformal band) and the remaining
kills (Poisson rate per remaining minute x predicted remaining duration).
"""
import argparse
import json
import os
import pickle
import sys
import urllib.parse
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error

import model as pm

DATA = pm.DATA
CHECKPOINTS = [5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 60]
MIN_REMAINING = 120
HIDE_FRACTION = 0.5
LIVE_COLS = ['minute', 'gold_adv', 'xp_adv', 'gold_slope5', 'gold_abs', 'kills_r', 'kills_d', 'kills_total',
             'kills_diff', 'kpm_so_far', 'towers_r_lost', 'towers_d_lost', 'towers_diff', 'rax_r_lost', 'rax_d_lost', 'rosh_r', 'rosh_d',
             'rosh_diff', 'rax_any']
PRE_COLS = ['pre_logit', 'pre_dur', 'pre_kpm', 'pm_logit', 'pm_has', 'game_no', 'is_current_patch']
MONOTONE = {'gold_adv': 1, 'xp_adv': 1, 'gold_slope5': 1, 'kills_diff': 1, 'towers_diff': 1, 'rosh_diff': 1, 'towers_r_lost': -1, 'towers_d_lost': 1,
            'rax_r_lost': -1, 'rax_d_lost': 1, 'pre_logit': 1, 'pm_logit': 1}
LGB_LIVE_WIN = dict(pm.LGB_WIN, n_estimators=600, num_leaves=15, min_child_samples=300)
LGB_LIVE_REG = dict(pm.LGB_REG, n_estimators=600, num_leaves=15, min_child_samples=300)
LGB_LIVE_RATE = dict(pm.LGB_RATE, min_child_samples=400)


def load_live():
    return json.loads((DATA / 'pro_live.json').read_text())


def state_at(series, t):
    """Live state at t seconds from the parsed series (what a spectator with no delay would see)."""
    minute = int(t // 60)
    gold, xp = series['gold'] or [0], series['xp'] or [0]
    g = lambda i: gold[max(0, min(i, len(gold) - 1))]
    kills_r = sum(1 for slot, times in series['kills'].items() if int(slot) < 128 for k in times if k is not None and k <= t)
    kills_d = sum(1 for slot, times in series['kills'].items() if int(slot) >= 128 for k in times if k is not None and k <= t)
    objs = [o for o in series['objs'] if o['t'] is not None and o['t'] <= t]
    towers = lambda side: sum(1 for o in objs if o['type'] == 'building_kill' and side in (o['key'] or '') and 'tower' in o['key'])
    rax = lambda side: sum(1 for o in objs if o['type'] == 'building_kill' and side in (o['key'] or '') and 'rax' in o['key'])
    rosh = lambda team: sum(1 for o in objs if o['type'] == 'CHAT_MESSAGE_ROSHAN_KILL' and o['team'] == team)
    return live_state(minute, g(minute), xp[max(0, min(minute, len(xp) - 1))], g(minute - 5),
                      kills_r, kills_d, towers('goodguys'), towers('badguys'), rax('goodguys'), rax('badguys'), rosh('2'), rosh('3'))


def live_state(minute, gold_adv, xp_adv, gold_5ago, kills_r, kills_d, towers_r_lost, towers_d_lost,
               rax_r_lost=0, rax_d_lost=0, rosh_r=0, rosh_d=0):
    """Feature dict from the raw live numbers (all from Radiant's point of view; *_lost = that side's buildings destroyed).
    xp_adv and gold_5ago may be None (a single snapshot): the models are trained with them hidden half the time."""
    gold_adv = float(gold_adv) if gold_adv is not None else 0.0
    return {
        'minute': minute, 'gold_adv': gold_adv, 'xp_adv': float(xp_adv) if xp_adv is not None else np.nan,
        'gold_slope5': gold_adv - float(gold_5ago) if gold_5ago is not None else np.nan,
        'gold_abs': abs(gold_adv), 'kills_r': kills_r, 'kills_d': kills_d, 'kills_total': kills_r + kills_d, 'kills_diff': kills_r - kills_d,
        'kpm_so_far': (kills_r + kills_d) / max(minute, 1), 'towers_r_lost': towers_r_lost, 'towers_d_lost': towers_d_lost,
        'towers_diff': towers_d_lost - towers_r_lost, 'rax_r_lost': rax_r_lost, 'rax_d_lost': rax_d_lost, 'rosh_r': rosh_r, 'rosh_d': rosh_d,
        'rosh_diff': rosh_r - rosh_d, 'rax_any': int(rax_r_lost + rax_d_lost > 0),
    }


def pre_oof(df, X):
    """Out-of-fold pre-match predictions (win logit, duration, kill rate): the pre-match models are refit every month on
    everything before it. Cached in data/pre_oof.parquet; the first 3 months have no prediction."""
    path = DATA / 'pre_oof.parquet'
    if path.exists():
        c = pd.read_parquet(path)
        if set(df['match_id']) <= set(c['match_id']):
            return c.set_index('match_id').reindex(df['match_id']).reset_index()
    out = pd.DataFrame({'match_id': df['match_id'].values, 'pre_logit': np.nan, 'pre_dur': np.nan, 'pre_kpm': np.nan})
    first = df['start_time'].min().to_period('M').to_timestamp() + pd.DateOffset(months=3)
    months = pd.date_range(first, df['start_time'].max() + pd.DateOffset(months=1), freq='MS')
    for a, b in zip(months[:-1], months[1:]):
        tr = (df['start_time'] < a).values
        te = ((df['start_time'] >= a) & (df['start_time'] < b)).values
        if te.sum() == 0:
            continue
        dtr, Xtr = df[tr], X[tr]
        w = pm.weights(dtr, dtr['start_time'].max()).values
        y = dtr['radiant_win'].astype(int).values
        p = (lgb.LGBMClassifier(**pm.LGB_WIN).fit(Xtr, y, sample_weight=w).predict_proba(X[te])[:, 1]
             + pm.make_pipeline(pm.SimpleImputer(strategy='median'), pm.StandardScaler(), pm.LogisticRegression(C=0.05, max_iter=2000))
             .fit(Xtr, y, logisticregression__sample_weight=w).predict_proba(X[te])[:, 1]) / 2
        cols = pm.Models.reg_cols(Xtr)
        dur = lgb.LGBMRegressor(objective='quantile', alpha=0.5, **pm.LGB_REG).fit(Xtr[cols], dtr['duration'].values, sample_weight=w).predict(X[te][cols])
        kpm = lgb.LGBMRegressor(objective='poisson', **pm.LGB_RATE).fit(Xtr[cols], dtr['total_kills'], sample_weight=w, init_score=np.log(dtr['duration'] / 60)).predict(X[te][cols], raw_score=True)
        out.loc[te, 'pre_logit'], out.loc[te, 'pre_dur'], out.loc[te, 'pre_kpm'] = pm.logit(p), dur, np.exp(kpm)
        print(f'pre-match OOF {a.date()}: {te.sum()} games', flush=True)
    out.to_parquet(path)
    return out


def build_checkpoints(df, X, live):
    """One row per (match, checkpoint minute) with pre-match features + live state; returns (features, meta)."""
    feats, meta = [], []
    oof = pre_oof(df, X)
    P = pd.concat([X[['pm_logit', 'pm_has', 'game_no', 'is_current_patch']].reset_index(drop=True), oof[['pre_logit', 'pre_dur', 'pre_kpm']]], axis=1)[PRE_COLS]
    for i, m in enumerate(df.to_dict('records')):
        s = live.get(str(m['match_id']))
        if not s or not s['gold']:
            continue
        pre = P.iloc[i].to_dict()
        for cp in CHECKPOINTS:
            t = cp * 60
            if t > m['duration'] - MIN_REMAINING:
                break
            st = state_at(s, t)
            feats.append({**pre, **st})
            meta.append({'match_id': m['match_id'], 'start_time': m['start_time'], 'patch': m['patch'], 'minute': cp, 'radiant_win': m['radiant_win'],
                         'remaining': m['duration'] - t, 'duration': m['duration'], 'kills_so_far': st['kills_total'],
                         'rem_total': m['total_kills'] - st['kills_total'], 'rem_radiant': m['radiant_kills'] - st['kills_r'],
                         'rem_dire': m['dire_kills'] - st['kills_d'], 'total_kills': m['total_kills']})
    feats = pd.DataFrame(feats)
    rng = np.random.default_rng(0)
    for c in ('xp_adv', 'gold_slope5'):
        feats.loc[rng.random(len(feats)) < HIDE_FRACTION, c] = np.nan
    return feats, pd.DataFrame(meta)


class LiveModels:
    def fit(self, X, meta, w):
        self.cols = list(X.columns)
        y = meta['radiant_win'].astype(int).values
        mono = [MONOTONE.get(c, 0) for c in self.cols]
        live_ix = [i for i, c in enumerate(self.cols) if c in LIVE_COLS]
        pre_ix = [i for i, c in enumerate(self.cols) if c not in LIVE_COLS or c == 'minute']
        blocks = dict(interaction_constraints=[live_ix, pre_ix])
        self.win_live = lgb.LGBMClassifier(**LGB_LIVE_WIN, monotone_constraints=[MONOTONE.get(c, 0) for c in LIVE_COLS]).fit(X[LIVE_COLS], y, sample_weight=w)
        self.win = pm.LogisticRegression(C=1.0, max_iter=1000).fit(self._stack(X), y, sample_weight=w)
        rem = meta['remaining'].values
        self.dur = {0.5: lgb.LGBMRegressor(objective='quantile', alpha=0.5, **LGB_LIVE_REG, **blocks).fit(X, rem, sample_weight=w)}
        n_cal = int(len(X) * pm.CALIB_FRACTION)
        fit, cal = slice(0, len(X) - n_cal), slice(len(X) - n_cal, len(X))
        for q in (0.1, 0.9):
            self.dur[q] = lgb.LGBMRegressor(objective='quantile', alpha=q, **LGB_LIVE_REG, **blocks).fit(X.iloc[fit], rem[fit], sample_weight=w[fit])
        scores = np.maximum(self.dur[0.1].predict(X.iloc[cal]) - rem[cal], rem[cal] - self.dur[0.9].predict(X.iloc[cal]))
        self.dur_q = np.quantile(scores, min(1.0, np.ceil((n_cal + 1) * 0.8) / n_cal))
        lo, hi = self.dur[0.1].predict(X.iloc[cal]) - self.dur_q, self.dur[0.9].predict(X.iloc[cal]) + self.dur_q
        p50 = lgb.LGBMRegressor(objective='quantile', alpha=0.5, **LGB_LIVE_REG, **blocks).fit(X.iloc[fit], rem[fit], sample_weight=w[fit]).predict(X.iloc[cal])
        res = (rem[cal] - p50) / np.maximum(hi - lo, 60)
        self.dur_res = np.sort(res - np.median(res))
        offset = np.log(np.maximum(rem, 60) / 60)
        self.kills = {t: lgb.LGBMRegressor(objective='poisson', **LGB_LIVE_RATE, **blocks).fit(X, np.maximum(meta[f'rem_{t}'], 0), sample_weight=w, init_score=offset)
                      for t in ('total', 'radiant', 'dire')}
        return self

    def _stack(self, X):
        """Stage 2 design: pre-match logit, market logit and the live-only model's logit, each also scaled by game minute so the
        fitted weights can shift from the prior to the game state as the game goes on."""
        m = X['minute'].values / 60.0
        live = pm.logit(self.win_live.predict_proba(X[LIVE_COLS])[:, 1])
        pre = np.nan_to_num(X['pre_logit'].values)
        mk = np.nan_to_num(X['pm_logit'].values)
        return np.column_stack([pre, pre * m, mk, mk * m, live, live * m, m])

    def predict(self, X, meta):
        X = X[self.cols]
        out = pd.DataFrame({'p_win': self.win.predict_proba(self._stack(X))[:, 1]}, index=X.index)
        out['rem_p50'] = np.maximum(self.dur[0.5].predict(X), 60)
        out['rem_p10'] = np.maximum(self.dur[0.1].predict(X) - self.dur_q, 30)
        out['rem_p90'] = np.maximum(self.dur[0.9].predict(X) + self.dur_q, out['rem_p10'] + 60)
        played = meta['minute'].values * 60
        for q in ('p50', 'p10', 'p90'):
            out[f'dur_{q}'] = played + out[f'rem_{q}']
        out['dur_over'] = pm.Models.p_over(self, out, pm.DUR_LINE)
        so_far = {'total': meta['kills_so_far'].values, 'radiant': meta['kills_r'].values if 'kills_r' in meta else None, 'dire': None}
        for t, mdl in self.kills.items():
            rate = np.exp(mdl.predict(X, raw_score=True))
            out[f'rate_{t}'] = rate
            out[f'rem_{t}'] = rate * out['rem_p50'] / 60
            out[f'lo_{t}'] = rate * out['rem_p10'] / 60
            out[f'hi_{t}'] = rate * out['rem_p90'] / 60
        out['pred_total'] = meta['kills_so_far'].values + out['rem_total']
        out['lo_total'] = meta['kills_so_far'].values + out['lo_total']
        out['hi_total'] = meta['kills_so_far'].values + out['hi_total']
        return out


def _weights(meta, t_end):
    age = (t_end - meta['start_time']).dt.total_seconds() / 86400
    return np.exp(-age / pm.DECAY_DAYS) * np.where(meta['patch'] == pm.CURRENT_PATCH, 1.0, pm.OLD_PATCH_WEIGHT)


def _dataset():
    df = pm.load()
    X, state = pm.build_features(df)
    Xc, meta = build_checkpoints(df, X, load_live())
    return df, X, Xc, meta, state


def evaluate():
    df, X, Xc, meta, _ = _dataset()
    cuts = pd.to_datetime(['2026-08-01', '2026-09-01', '2026-10-01', '2026-11-01', '2026-12-01'])
    folds = [(str(a.date()), a, b) for a, b in zip(cuts[:-1], cuts[1:])]
    slam = df.loc[df['leagueid'] == 20208, 'start_time'].min()
    folds.append(('BLAST Slam IX', slam, pd.Timestamp('2099-01-01')))
    rows = []
    for name, a, b in folds:
        tr = (meta['start_time'] < a).values
        te = ((meta['start_time'] >= a) & (meta['start_time'] < b)).values
        trm = (df['start_time'] < a).values
        if te.sum() == 0:
            continue
        mdl = LiveModels().fit(Xc[tr], meta[tr], _weights(meta[tr], meta.loc[tr, 'start_time'].max()))
        pre = pm.Models().fit(X[trm], df[trm], pm.weights(df[trm], df.loc[trm, 'start_time'].max()).values)
        pre_pred = pre.predict(X[(df['start_time'] >= a).values & (df['start_time'] < b).values])
        pre_by_match = pd.DataFrame({'match_id': df.loc[pre_pred.index, 'match_id'].values, 'pre_win': pre_pred['p_win'].values,
                                     'pre_dur': pre_pred['dur_p50'].values, 'pre_kills': pre_pred['pred_total_kills'].values})
        pred = mdl.predict(Xc[te], meta[te])
        mt = meta[te].merge(pre_by_match, on='match_id', how='left')
        pred.index = mt.index
        for cp, g in mt.groupby('minute'):
            p = pred.loc[g.index]
            y = g['radiant_win'].astype(int).values
            rows.append({'fold': name, 'minute': cp, 'n': len(g),
                         'll_live': log_loss(y, np.clip(p['p_win'], 0.02, 0.98), labels=[0, 1]),
                         'll_pre': log_loss(y, np.clip(g['pre_win'], 0.02, 0.98), labels=[0, 1]),
                         'acc_live': ((p['p_win'] > 0.5) == y).mean(),
                         'dur_mae_live': mean_absolute_error(g['duration'], p['dur_p50']) / 60,
                         'dur_mae_pre': mean_absolute_error(g['duration'], g['pre_dur']) / 60,
                         'dur_cover80': ((g['duration'] >= p['dur_p10']) & (g['duration'] <= p['dur_p90'])).mean(),
                         'kills_mae_live': mean_absolute_error(g['total_kills'], p['pred_total']),
                         'kills_mae_pre': mean_absolute_error(g['total_kills'], g['pre_kills']),
                         'kills_cover80': ((g['total_kills'] >= p['lo_total']) & (g['total_kills'] <= p['hi_total'])).mean()})
    res = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(res.round(3).to_string(index=False))
    res.to_csv(DATA / 'live_evaluation.csv', index=False)
    return res


def train():
    df, X, Xc, meta, _ = _dataset()
    mdl = LiveModels().fit(Xc, meta, _weights(meta, meta['start_time'].max()))
    imp = pd.Series(mdl.win_live.feature_importances_, index=LIVE_COLS).sort_values(ascending=False)
    print('top live win features:\n', imp.head(8).to_string())
    print('stack weights [pre, pre*m, market, market*m, live, live*m, m]:', np.round(mdl.win.coef_[0], 2))
    pickle.dump({'models': mdl, 'as_of': meta['start_time'].max(), 'n_rows': len(Xc)}, open(DATA / 'live_model.pkl', 'wb'))
    print('saved data/live_model.pkl', len(Xc), 'checkpoint rows')


def load_live_bundle():
    return pickle.load(open(DATA / 'live_model.pkl', 'rb'))


def predict_live(live_bundle, pre, state):
    """pre = model.predict_match(...) output (carries the feature row); state = live_state(...) dict."""
    pf = pre['_features']
    f = {'pre_logit': pm.logit(pre['p_model']), 'pre_dur': pre['dur_p50'] * 60, 'pre_kpm': pre['kills_rate'], 'pm_logit': pf['pm_logit'],
         'pm_has': pf['pm_has'], 'game_no': pf['game_no'], 'is_current_patch': pf['is_current_patch'], **state}
    meta = pd.DataFrame([{'minute': state['minute'], 'kills_so_far': state['kills_total'], 'kills_r': state['kills_r']}])
    p = live_bundle['models'].predict(pd.DataFrame([f]), meta).iloc[0]
    so_far_r, so_far_d = state['kills_r'], state['kills_d']
    return {
        'minute': state['minute'], 'p_win': float(p.p_win), 'dur_p50': float(p.dur_p50) / 60, 'dur_p10': float(p.dur_p10) / 60,
        'dur_p90': float(p.dur_p90) / 60, 'dur_over': float(p.dur_over), 'kills': float(p.pred_total), 'kills_lo': float(p.lo_total), 'kills_hi': float(p.hi_total),
        'kills_radiant': so_far_r + float(p.rem_radiant), 'kills_dire': so_far_d + float(p.rem_dire), 'kills_rate': float(p.rate_total),
        'state': state,
    }


def _get(url):
    req = urllib.request.Request(url, headers=pm.__dict__.get('HEADERS', {'User-Agent': 'dota-predictor/0.1'}))
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _popcount(x):
    return bin(x).count('1')


def _parse_opendota(g):
    b = int(g.get('building_state') or 0)
    heroes = [p['hero_id'] for p in sorted(g.get('players', []), key=lambda p: (p.get('team', 0), p.get('player_slot', 0)))]
    minute = int((g.get('game_time') or 0) // 60)
    state = live_state(minute, g.get('radiant_lead', 0), None, None, g.get('radiant_score', 0), g.get('dire_score', 0),
                       11 - _popcount(b & 0x7FF), 11 - _popcount((b >> 17) & 0x7FF), 6 - _popcount((b >> 11) & 0x3F), 6 - _popcount((b >> 28) & 0x3F))
    info = {'source': 'opendota live', 'match_id': g.get('match_id'), 'delay': g.get('delay'), 'radiant': g.get('team_name_radiant') or '',
            'dire': g.get('team_name_dire') or '', 'r_team_id': g.get('team_id_radiant'), 'd_team_id': g.get('team_id_dire'),
            'league_id': g.get('league_id'), 'series_id': g.get('series_id'), 'spectators': g.get('spectators'),
            'r_heroes': [pm.HEROES.get(h, str(h)) for h in heroes[:5]], 'd_heroes': [pm.HEROES.get(h, str(h)) for h in heroes[5:10]]}
    return state, info


_LEAGUES = None


def league_name(lid):
    global _LEAGUES
    path = DATA / 'leagues.json'
    if _LEAGUES is None:
        _LEAGUES = json.loads(path.read_text()) if path.exists() else {}
    if str(lid) not in _LEAGUES:
        _LEAGUES = {str(l['leagueid']): l.get('name') or '' for l in _get('https://api.opendota.com/api/leagues')}
        _LEAGUES.setdefault(str(lid), '')
        path.write_text(json.dumps(_LEAGUES))
    return _LEAGUES[str(lid)]


def live_games(tiers=('main',)):
    """All league games currently on OpenDota's live feed whose league is in `tiers` (None = every league game)."""
    out = []
    for g in _get('https://api.opendota.com/api/live'):
        if not g.get('league_id') or g.get('deactivate_time'):
            continue
        name = league_name(g['league_id'])
        tier = pm.league_tier(name)
        if tiers and tier not in tiers:
            continue
        state, info = _parse_opendota(g)
        info.update(league=name, tier=tier)
        out.append((state, info))
    return out


def _market(events, rname, dname, game_no=None):
    """(game_no, P(radiant) for that game, series price, note) from Polymarket; game_no defaults to the first unresolved game market."""
    import odds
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
        series_p, games = None, {}
        for g, mk in sorted(ms):
            prices = json.loads(mk.get('outcomePrices') or '[]')
            if len(prices) != 2:
                continue
            p = float(prices[idx])
            if g == 0:
                series_p = p
            elif not mk.get('closed') and min(p, 1 - p) > 0.02:
                games[g] = p
        g = game_no if game_no in games else (min(games) if games and not game_no else game_no)
        if g not in games:
            return g, None, series_p, f'{e["title"]}: no open market for game {g}'
        return g, games[g], series_p, f'{e["title"]} game {g} price {games[g]:.3f}'
    return game_no, None, None, None


def series_matches(series_ids):
    """{series_id: [match_id, ...]} of matches OpenDota already holds for these series (finished games appear within minutes)."""
    import fetch
    ids = sorted({int(x) for x in series_ids if x})
    if not ids:
        return {}
    try:
        rows = fetch.explorer(f"select series_id, match_id from matches where series_id in ({','.join(map(str, ids))})", retries=1)
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for r in rows:
        out.setdefault(int(r['series_id']), []).append(int(r['match_id']))
    return out


TIER2_LIVE = ('main', 'tier2', 'qual')


def predict_games(bundle, live_bundle, games, use_market=True, bundle2=None):
    """Pre-match + live predictions for each (state, info) from live_games(); tier-2/qualifier games use bundle2 when given."""
    import odds
    events = None
    if use_market:
        try:
            events = odds.get_json(f'{odds.GAMMA}/events?tag_slug=dota-2&limit=100&closed=false&order=startDate&ascending=false', retries=2)
        except Exception as e:  # noqa: BLE001
            events = None
    series = series_matches(i.get('series_id') for _, i in games)
    out = []
    for state, info in games:
        row = {**info, 'state': state}
        try:
            radiant = bundle['teams'].get(info.get('r_team_id')) or info['radiant']
            dire = bundle['teams'].get(info.get('d_team_id')) or info['dire']
            r, d = info['r_heroes'], info['d_heroes']
            full = len(r) == 5 and len(d) == 5 and len(set(r + d)) == 10
            earlier = [m for m in series.get(int(info.get('series_id') or 0), []) if m < int(info['match_id'] or 0)]
            game_no = 1 + len(earlier) if info.get('series_id') in series else None
            game_no, odds_p, series_p, note = _market(events, radiant, dire, game_no) if events else (game_no, None, None, None)
            b = bundle2 if bundle2 is not None and info.get('tier') in ('tier2', 'qual') else bundle
            radiant = b['teams'].get(info.get('r_team_id')) or info['radiant']
            dire = b['teams'].get(info.get('d_team_id')) or info['dire']
            pre = pm.predict_match(b, radiant, dire, r if full else [], d if full else [], 3, game_no or 1, 'radiant',
                                   info.get('tier') == 'main', info.get('league_id') or 0, odds_p, tier=info.get('tier'))
            row.update(game_no=game_no, market_series=series_p, market_note=note)
            if live_bundle is not None and state['minute'] >= 5:
                row['live'] = predict_live(live_bundle, pre, state)
            pre.pop('_features')
            row['pre'] = pre
        except Exception as e:  # noqa: BLE001
            row['error'] = f'{type(e).__name__}: {e}'
        out.append(row)
    return out


def feed(radiant, dire):
    """Current state of the live game between two teams: OpenDota /live (Steam's top live games), or Steam's
    GetLiveLeagueGames when STEAM_KEY is set. Returns (state, info) or raises if no such game is live."""
    import odds
    key = os.environ.get('STEAM_KEY')
    if key:
        g = _steam_game(key, radiant, dire, odds)
        if g:
            return g
    for g in _get('https://api.opendota.com/api/live'):
        rn, dn = g.get('team_name_radiant') or '', g.get('team_name_dire') or ''
        if g.get('league_id') and odds.same_team(rn, radiant) and odds.same_team(dn, dire):
            return _parse_opendota(g)
    raise ValueError(f'no live league game found for {radiant} vs {dire}')


def _steam_game(key, radiant, dire, odds):
    url = 'https://api.steampowered.com/IDOTA2Match_570/GetLiveLeagueGames/v1/?' + urllib.parse.urlencode({'key': key})
    for g in _get(url).get('result', {}).get('games', []):
        rn, dn = (g.get('radiant_team') or {}).get('team_name', ''), (g.get('dire_team') or {}).get('team_name', '')
        if not (odds.same_team(rn, radiant) and odds.same_team(dn, dire)) or 'scoreboard' not in g:
            continue
        sb = g['scoreboard']
        rad, dr = sb['radiant'], sb['dire']
        nw = lambda side: sum(p.get('net_worth', 0) for p in side.get('players', []))
        xp = lambda side: sum(p.get('xp', 0) for p in side.get('players', []))
        minute = int(sb.get('duration', 0) // 60)
        state = live_state(minute, nw(rad) - nw(dr), xp(rad) - xp(dr), None, rad.get('score', 0), dr.get('score', 0),
                           11 - _popcount(rad.get('tower_state', 0x7FF)), 11 - _popcount(dr.get('tower_state', 0x7FF)),
                           6 - _popcount(rad.get('barracks_state', 0x3F)), 6 - _popcount(dr.get('barracks_state', 0x3F)))
        heroes = [p['hero_id'] for p in rad.get('players', [])] + [p['hero_id'] for p in dr.get('players', [])]
        return state, {'source': 'steam live league games', 'match_id': g.get('match_id'), 'delay': g.get('stream_delay_s'), 'radiant': rn, 'dire': dn,
                       'r_heroes': [pm.HEROES.get(h, str(h)) for h in heroes[:5]], 'd_heroes': [pm.HEROES.get(h, str(h)) for h in heroes[5:10]]}
    return None


def _print(o):
    print(f'minute {o["minute"]}: win prob Radiant {o["p_win"]:.1%}   duration median {o["dur_p50"]:.1f} min (80% band {o["dur_p10"]:.0f}-{o["dur_p90"]:.0f}, over {pm.DUR_LINE}: {o["dur_over"]:.0%})   '
          f'kills {o["kills"]:.1f} (80% band {o["kills_lo"]:.0f}-{o["kills_hi"]:.0f})  radiant {o["kills_radiant"]:.1f} dire {o["kills_dire"]:.1f}')


if __name__ == '__main__':
    import live as _l
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('evaluate')
    sub.add_parser('train')
    gp = sub.add_parser('games')
    gp.add_argument('--all', action='store_true', help='every league game, not just tier-1')
    gp.add_argument('--no-market', action='store_true')
    for name in ('predict', 'feed'):
        p = sub.add_parser(name)
        p.add_argument('--radiant', required=True)
        p.add_argument('--dire', required=True)
        p.add_argument('--r', default='')
        p.add_argument('--d', default='')
        p.add_argument('--bo', type=int, default=3)
        p.add_argument('--game', type=int, default=1)
        p.add_argument('--premium', action='store_true')
        p.add_argument('--league', type=int, default=0)
        if name == 'predict':
            p.add_argument('--minute', type=int, required=True)
            p.add_argument('--gold', type=float, default=0, help='Radiant net-worth lead')
            p.add_argument('--xp', type=float, default=None)
            p.add_argument('--kills', default='0,0', help='radiant,dire')
            p.add_argument('--towers', default='0,0', help='towers LOST by radiant,dire')
            p.add_argument('--rax', default='0,0')
            p.add_argument('--rosh', default='0,0', help='Roshan kills radiant,dire')
    a = ap.parse_args()
    if a.cmd == 'evaluate':
        _l.evaluate()
    elif a.cmd == 'train':
        _l.train()
    elif a.cmd == 'games':
        b2 = pm.load_bundle('tier2') if (DATA / pm.PROFILES['tier2']['file']).exists() else None
        rows = _l.predict_games(pm.load_bundle(), _l.load_live_bundle(), _l.live_games(None if a.all else (_l.TIER2_LIVE if b2 else ('main',))), not a.no_market, b2)
        for o in rows:
            print(f'{o["league"]} [{o["tier"]}]  {o["radiant"]} vs {o["dire"]}  minute {o["state"]["minute"]} (feed delay {o["delay"]}s)  '
                  f'gold {o["state"]["gold_adv"]:+.0f}  kills {o["state"]["kills_r"]}-{o["state"]["kills_d"]}')
            if 'error' in o:
                print('   ', o['error'])
                continue
            p = o['pre']
            print(f'    pre-match: win {p["p_win"]:.1%} (model {p["p_model"]:.1%}' + (f', market {p["market"]:.1%} game {o["game_no"]}' if p['market'] is not None else '')
                  + f')  duration {p["dur_p50"]:.1f} (over {pm.DUR_LINE}: {p["dur_over"]:.0%})  kills {p["kills"]:.1f}' + ('  PRE-DRAFT' if p['pre_draft'] else ''))
            if 'live' in o:
                print('    live', end=' ')
                _l._print(o['live'])
        if not rows:
            print('no live games')
    else:
        bundle, lb = pm.load_bundle(), _l.load_live_bundle()
        if a.cmd == 'feed':
            state, info = _l.feed(a.radiant, a.dire)
            print(info)
            r, d = (info['r_heroes'], info['d_heroes']) if not a.r else (a.r.split(','), a.d.split(','))
        else:
            kr, kd = map(int, a.kills.split(','))
            tr, td = map(int, a.towers.split(','))
            xr, xd = map(int, a.rax.split(','))
            rr, rd = map(int, a.rosh.split(','))
            state = _l.live_state(a.minute, a.gold, a.xp, None, kr, kd, tr, td, xr, xd, rr, rd)
            r, d = a.r.split(','), a.d.split(',')
        pre = pm.predict_match(bundle, a.radiant, a.dire, r, d, a.bo, a.game, 'radiant', a.premium, a.league)
        print(f'pre-match: win {pre["p_win"]:.1%}  duration {pre["dur_p50"]:.1f}  kills {pre["kills"]:.1f}')
        _l._print(_l.predict_live(lb, pre, state))
