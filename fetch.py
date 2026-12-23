"""Pull pro match data from OpenDota into data/.

Usage:
  python fetch.py train --days 1095       # bulk pull via explorer SQL (matches, drafts, players, teams)
  python fetch.py league 20208 --name blast_slam_9   # full match JSON for one league
  python fetch.py live                    # per-minute gold/xp, objectives, kill times for tier-1 games (resumable)
  python fetch.py pubs                    # weekly divine+ pub hero stats (resumable; OpenDota keeps ~1 year)
  python fetch.py constants
"""
import argparse
import collections
import concurrent.futures
import json
import pathlib
import time
import urllib.parse
import urllib.request

BASE = 'https://api.opendota.com/api'
DATA = pathlib.Path(__file__).parent / 'data'
HEADERS = {'User-Agent': 'dota-predictor/0.1'}


def get(path, params=None, retries=3):
    url = f'{BASE}/{path}'
    if params:
        url += '?' + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=180) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            print(f'retry {path}: {e}')
            time.sleep(5 * (attempt + 1))


def explorer(sql, retries=3):
    res = get('explorer', {'sql': sql}, retries=retries)
    if res.get('err'):
        raise RuntimeError(res['err'])
    return res['rows']


def save(name, obj):
    DATA.mkdir(exist_ok=True)
    p = DATA / name
    p.write_text(json.dumps(obj))
    print(f'wrote {p} ({len(obj)} records)')


MATCH_FILTER = """m.start_time > extract(epoch from now() - interval '{hi} days')
  AND m.start_time <= extract(epoch from now() - interval '{lo} days')
  AND l.tier IN ('premium','professional')"""
CHUNK_DAYS = 365


def fetch_train(days):
    out = {'pro_matches.json': [], 'pro_players.json': [], 'teams.json': []}
    for lo in range(0, days, CHUNK_DAYS):
        for name, rows in fetch_window(lo, min(lo + CHUNK_DAYS, days)).items():
            out[name].extend(rows)
    fetched = {m['match_id'] for m in out['pro_matches.json']}
    for name in out:
        p = DATA / name
        if p.exists():
            old = json.loads(p.read_text())
            if name == 'teams.json':
                out[name] = old + out[name]
            else:
                out[name] = [r for r in old if r['match_id'] not in fetched] + out[name]
    out['teams.json'] = list({t['team_id']: t for t in out['teams.json']}.values())
    for name, rows in out.items():
        save(name, rows)


def fetch_window(lo, hi):
    where = MATCH_FILTER.format(lo=lo, hi=hi)
    print(f'window {lo}..{hi} days ago')
    matches = explorer(f"""
SELECT m.match_id, m.start_time, m.duration, m.radiant_win, m.radiant_score, m.dire_score,
  m.radiant_team_id, m.dire_team_id, m.leagueid, l.name AS league_name, l.tier,
  m.series_id, m.series_type, mp.patch,
  (SELECT json_agg(json_build_object('hero_id',pb.hero_id,'team',pb.team,'is_pick',pb.is_pick,'ord',pb.ord) ORDER BY pb.ord)
     FROM picks_bans pb WHERE pb.match_id = m.match_id) AS picks_bans
FROM matches m
JOIN leagues l ON l.leagueid = m.leagueid
LEFT JOIN match_patch mp ON mp.match_id = m.match_id
WHERE {where}
ORDER BY m.match_id""")
    players = explorer(f"""
SELECT pm.match_id, pm.account_id, pm.player_slot, pm.hero_id
FROM player_matches pm
JOIN matches m ON m.match_id = pm.match_id
JOIN leagues l ON l.leagueid = m.leagueid
WHERE {where}
ORDER BY pm.match_id, pm.player_slot""")
    teams = explorer(f"""
SELECT DISTINCT t.team_id, t.name, t.tag
FROM teams t
JOIN matches m ON m.radiant_team_id = t.team_id OR m.dire_team_id = t.team_id
JOIN leagues l ON l.leagueid = m.leagueid
WHERE {where}""")
    return {'pro_matches.json': matches, 'pro_players.json': players, 'teams.json': teams}


def fetch_league(league_id, name):
    ids = [m['match_id'] for m in get(f'leagues/{league_id}/matches')]
    out = []
    for mid in ids:
        out.append(get(f'matches/{mid}'))
        time.sleep(1.1)
    save(f'{name}_raw.json', out)


PUB_FILTER = "avg_rank_tier >= 70 AND lobby_type = 7 AND game_mode = 22"
PUB_CHUNK = 1_500_000
PUB_WORKERS = 1


def fetch_pubs(since):
    """Weekly hero pick/win/duration totals from divine+ ranked all-pick pubs (OpenDota public_matches sample)."""
    path = DATA / 'pub_hero_weeks.json'
    done = json.loads(path.read_text()) if path.exists() else {}
    weeks = explorer(f"""
SELECT date_trunc('week', to_timestamp(start_time))::date AS wk, min(match_id) AS mid
FROM matches WHERE start_time > extract(epoch from timestamp '{since}') GROUP BY 1 ORDER BY 1""")
    last = explorer("SELECT max(match_id) AS mid FROM public_matches")[0]['mid'] + 1
    bounds = [(w['wk'][:10], w['mid']) for w in weeks] + [('end', last)]
    jobs = [(wk, a, min(a + PUB_CHUNK, hi)) for (wk, lo), (_, hi) in zip(bounds, bounds[1:]) if wk not in done
            for a in range(lo, hi, PUB_CHUNK)]
    pending = collections.Counter(j[0] for j in jobs)
    partial = {}
    with concurrent.futures.ThreadPoolExecutor(PUB_WORKERS) as pool:
        for wk, rows in pool.map(lambda j: (j[0], pub_chunk(j[1], j[2])), jobs):
            week = partial.setdefault(wk, {})
            for r in rows:
                c = week.setdefault(str(r['hero_id']), [0, 0, 0])
                c[0] += int(r['picks'])
                c[1] += int(r['wins'])
                c[2] += int(r['dur'])
            pending[wk] -= 1
            if pending[wk] == 0:
                done[wk] = week
                path.write_text(json.dumps(done))
                print(f'{wk}: {sum(v[0] for v in week.values()) // 10} games', flush=True)


def pub_chunk(lo, hi):
    sub = f"SELECT radiant_win, duration, radiant_team, dire_team FROM public_matches WHERE match_id >= {lo} AND match_id < {hi} AND {PUB_FILTER}"
    return explorer(f"""
SELECT h AS hero_id, count(*) AS picks, sum(CASE WHEN (side = 0) = radiant_win THEN 1 ELSE 0 END) AS wins, sum(duration) AS dur
FROM (SELECT radiant_win, duration, unnest(radiant_team) AS h, 0 AS side FROM ({sub}) a
      UNION ALL SELECT radiant_win, duration, unnest(dire_team), 1 FROM ({sub}) b) x
GROUP BY h""", retries=10)


LIVE_CHUNK = 300


def fetch_live(ids):
    """Per-minute gold/xp advantage, building and Roshan events and kill times for the given match ids (resumable)."""
    path = DATA / 'pro_live.json'
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [i for i in ids if str(i) not in done]
    print(f'{len(todo)} matches to fetch')
    for a in range(0, len(todo), LIVE_CHUNK):
        chunk = ','.join(str(i) for i in todo[a:a + LIVE_CHUNK])
        rows = explorer(f"""
SELECT match_id, radiant_gold_adv AS gold, radiant_xp_adv AS xp,
  (SELECT json_agg(json_build_object('t', (o->>'time')::int, 'type', o->>'type', 'team', o->>'team', 'key', o->>'key'))
     FROM unnest(objectives) o WHERE o->>'type' IN ('building_kill', 'CHAT_MESSAGE_ROSHAN_KILL')) AS objs
FROM matches WHERE match_id IN ({chunk})""", retries=8)
        kills = explorer(f"""
SELECT match_id, player_slot, (SELECT array_agg((k->>'time')::int) FROM unnest(kills_log) k) AS times
FROM player_matches WHERE match_id IN ({chunk})""", retries=8)
        per = {}
        for k in kills:
            per.setdefault(str(k['match_id']), {})[str(k['player_slot'])] = k['times'] or []
        for r in rows:
            done[str(r['match_id'])] = {'gold': r['gold'], 'xp': r['xp'], 'objs': r['objs'] or [], 'kills': per.get(str(r['match_id']), {})}
        path.write_text(json.dumps(done))
        print(f'{min(a + LIVE_CHUNK, len(todo))}/{len(todo)}', flush=True)


def fetch_constants():
    save('patches.json', get('constants/patch'))
    save('heroes.json', get('constants/heroes'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--days', type=int, default=365, help='re-fetch this many days and merge into the existing files')
    lg = sub.add_parser('league')
    lg.add_argument('league_id', type=int)
    lg.add_argument('--name', required=True)
    lv = sub.add_parser('live')
    pb = sub.add_parser('pubs')
    pb.add_argument('--since', default='2026-03-23')
    sub.add_parser('constants')
    a = ap.parse_args()
    if a.cmd == 'train':
        fetch_train(a.days)
    elif a.cmd == 'league':
        fetch_league(a.league_id, a.name)
    elif a.cmd == 'pubs':
        fetch_pubs(a.since)
    elif a.cmd == 'live':
        import pandas as pd
        df = pd.read_parquet(DATA / 'matches.parquet')
        import model
        fetch_live(df.loc[df['league_name'].map(model.league_tier) == 'main', 'match_id'].tolist())
    else:
        fetch_constants()
