"""Polymarket odds for pro Dota 2 games.

  python odds.py fetch    # all dota2-* events + price history -> data/polymarket_events.json, data/polymarket_prices.json
  python odds.py join     # match to data/matches.parquet -> data/odds.parquet
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

DATA = pathlib.Path(__file__).parent / 'data'
GAMMA = 'https://gamma-api.polymarket.com'
CLOB = 'https://clob.polymarket.com'
DATA_API = 'https://data-api.polymarket.com/v2'
UA = 'dota-predictor/0.1'


def get_json(url, retries=10):
    for attempt in range(retries):
        r = subprocess.run(['curl', '-s', '--compressed', '--retry', '2', '--max-time', '90', '-A', UA, url], capture_output=True, text=True)
        try:
            d = json.loads(r.stdout)
            if not (isinstance(d, dict) and d.get('error')):
                return d
        except json.JSONDecodeError:
            pass
        time.sleep(min(30, 3 * (attempt + 1)))
    raise RuntimeError(f'failed: {url}')


EVENTS_PATH = DATA / 'polymarket_events.json'
MAX_OFFSET = 2000


def fetch_events():
    """Newest-first pages, saved after each page so a flaky API can be resumed."""
    store = json.loads(EVENTS_PATH.read_text()) if EVENTS_PATH.exists() else {'done': {}, 'events': {}}
    for closed in ('false', 'true'):
        full = store['done'].get(closed, 0) > MAX_OFFSET
        off = 0
        while off <= MAX_OFFSET:
            page = get_json(f'{GAMMA}/events?tag_slug=dota-2&limit=100&closed={closed}&order=startDate&ascending=false&offset={off}')
            new = 0
            for e in page:
                if e.get('slug', '').startswith('dota2-'):
                    new += e['slug'] not in store['events'] or e.get('closed') != store['events'][e['slug']].get('closed')
                    store['events'][e['slug']] = e
            print(f'closed={closed} offset={off} got={len(page)} new={new} total={len(store["events"])}', file=sys.stderr)
            off += 100
            store['done'][closed] = off if len(page) == 100 else MAX_OFFSET + 1
            EVENTS_PATH.write_text(json.dumps(store))
            if len(page) < 100 or (full and new == 0):
                break
    return list(store['events'].values())


def load_events():
    return list(json.loads(EVENTS_PATH.read_text())['events'].values())


def game_markets(event):
    """(game_no or 0 for series, market) for each winner market of a match event."""
    out = []
    for m in event.get('markets', []):
        q = m.get('question', '')
        g = re.search(r'Game (\d+) Winner', q)
        if g:
            out.append((int(g.group(1)), m))
        elif m.get('sportsMarketType') == 'moneyline':
            out.append((0, m))
    return out


def fetch_prices(events):
    prices_path = DATA / 'polymarket_prices.json'
    prices = json.loads(prices_path.read_text()) if prices_path.exists() else {}
    todo = {}
    for e in events:
        t0 = int(pd.Timestamp(e['startDate']).timestamp()) - 86400
        for _, m in game_markets(e):
            toks = json.loads(m.get('clobTokenIds') or '[]')
            if toks and not prices.get(toks[0]):
                t1 = int(pd.Timestamp(m.get('endDate') or e.get('endDate') or e['startDate']).timestamp()) + 3 * 86400
                todo[toks[0]] = (t0, t1)
    todo = list(todo.items())
    print(f'{len(todo)} token histories to fetch', file=sys.stderr)

    def one(item):
        tok, (t0, t1) = item
        try:
            d = get_json(f'{DATA_API}/prices-history?tokenId={tok}&start={t0}&end={t1}&bucketSeconds=600&limit=10000').get('data', [])
            return tok, [{'t': x['timestamp'], 'p': x['price']} for x in d]
        except RuntimeError as e:
            print(e, file=sys.stderr)
            return tok, None

    with ThreadPoolExecutor(6) as ex:
        for i, (tok, hist) in enumerate(ex.map(one, todo)):
            if hist is not None:
                prices[tok] = hist
            if i % 200 == 199:
                prices_path.write_text(json.dumps(prices))
                print(f'{i + 1}/{len(todo)}', file=sys.stderr)
    prices_path.write_text(json.dumps(prices))
    return prices


def norm(name):
    s = re.sub(r'[^a-z0-9 ]', ' ', (name if isinstance(name, str) else '').lower())
    s = re.sub(r'\b(team|gaming|esports|esport|e sports|club)\b', ' ', s)
    return ' '.join(s.split())


ALIASES = {
    'natus vincere': 'navi', 'na vi': 'navi',
    'nigma galaxy': 'nigma', 'talon': 'talon', 'xtreme': 'xg', 'tundra': 'tundra',
}


def key(name):
    n = norm(name)
    return ALIASES.get(n, n)


def same_team(a, b):
    ka, kb = key(a), key(b)
    if not ka or not kb:
        return False
    if ka == kb or ka in kb or kb in ka:
        return True
    ta, tb = set(ka.split()), set(kb.split())
    return len(ta & tb) >= 1 and (len(ta & tb) / min(len(ta), len(tb))) >= 0.5


def price_before(history, ts, max_hours=36):
    """Last traded price before ts (unix seconds), if within max_hours."""
    best = None
    for pt in history:
        if pt['t'] <= ts:
            best = pt
        else:
            break
    if best and ts - best['t'] <= max_hours * 3600:
        return best['p'], (ts - best['t']) / 60
    return None, None


def link(events, df):
    """Yield (match row, event, radiant outcome index, game_no) for every match with a Polymarket event.

    game_no counts games of the same event in time order (OpenDota series_id is often 0)."""
    event_games = {}
    unmatched_teams = set()
    for m in df.to_dict('records'):
        t0 = m['start_time']
        ts = int(t0.timestamp())
        cands = []
        for e in events:
            sd = pd.Timestamp(e.get('startDate', '') or '1970-01-01').tz_localize(None)
            if abs((sd - t0).total_seconds()) > 4 * 86400:
                continue
            ms = game_markets(e)
            if not ms:
                continue
            outs = json.loads(ms[0][1].get('outcomes') or '[]')
            if len(outs) != 2:
                continue
            rr = same_team(outs[0], m['radiant_team']) and same_team(outs[1], m['dire_team'])
            dd = same_team(outs[0], m['dire_team']) and same_team(outs[1], m['radiant_team'])
            if rr or dd:
                gst = ms[0][1].get('gameStartTime')
                gap = abs((pd.Timestamp(gst).tz_localize(None) - t0).total_seconds()) / 3600 if gst else 99
                cands.append((gap, e, 0 if rr else 1))
        if not cands:
            if m['league_name'] and 'BLAST' in (m['league_name'] or ''):
                unmatched_teams.add((m['radiant_team'], m['dire_team']))
            continue
        cands.sort(key=lambda x: x[0])
        gap, e, rad_idx = cands[0]
        if gap > 30:
            continue
        game_no = event_games.get(e['slug'], 0) + 1
        event_games[e['slug']] = game_no
        yield m, e, rad_idx, game_no
    if unmatched_teams:
        print('unmatched BLAST pairings:', sorted(unmatched_teams, key=str))


def join():
    events = load_events()
    df = pd.read_parquet(DATA / 'matches.parquet').sort_values(['start_time', 'match_id'])
    links = list(link(events, df))
    print(f'{len(links)} matches linked to Polymarket events')
    prices = fetch_prices([e for _, e, _, _ in links])
    rows = []
    for m, e, rad_idx, game_no in links:
        ts = int(m['start_time'].timestamp())
        rec = {'match_id': m['match_id'], 'pm_event': e['slug'], 'pm_game_no': game_no}
        for g, mk in game_markets(e):
            toks = json.loads(mk.get('clobTokenIds') or '[]')
            hist = prices.get(toks[0], []) if toks else []
            p, mins = price_before(hist, ts)
            if p is None:
                continue
            p_rad = p if rad_idx == 0 else 1 - p
            if g == game_no:
                rec['pm_prob'], rec['pm_minutes_before'] = p_rad, mins
                rec['pm_volume'] = float(mk.get('volumeNum') or 0)
            elif g == 0:
                rec['pm_series_prob'], rec['pm_series_minutes_before'] = p_rad, mins
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_parquet(DATA / 'odds.parquet')
    print(f'with game price: {out["pm_prob"].notna().sum() if "pm_prob" in out else 0}; '
          f'with series price: {out["pm_series_prob"].notna().sum() if "pm_series_prob" in out else 0}')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fetch', 'join'])
    a = ap.parse_args()
    if a.cmd == 'fetch':
        print(f'{len(fetch_events())} match events saved')
    else:
        join()
