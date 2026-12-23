"""Flatten data/*.json from fetch.py into one row per match (data/matches.parquet)."""
import json
import pathlib

import pandas as pd

DATA = pathlib.Path(__file__).parent / 'data'


def hero_names():
    return {int(k): v['localized_name'] for k, v in json.loads((DATA / 'heroes.json').read_text()).items()}


def build():
    matches = json.loads((DATA / 'pro_matches.json').read_text())
    players = pd.DataFrame(json.loads((DATA / 'pro_players.json').read_text()))
    teams = {t['team_id']: t['name'] for t in json.loads((DATA / 'teams.json').read_text())}
    slots = players.sort_values(['match_id', 'player_slot']).groupby('match_id')
    acc = slots['account_id'].apply(list).to_dict()
    slot_heroes = slots['hero_id'].apply(list).to_dict()

    rows = []
    for m in matches:
        pb = m['picks_bans'] or []
        picks = [p for p in pb if p['is_pick']]
        bans = [p for p in pb if not p['is_pick']]
        r_picks = [p['hero_id'] for p in picks if p['team'] == 0]
        d_picks = [p['hero_id'] for p in picks if p['team'] == 1]
        heroes = slot_heroes.get(m['match_id'], [])
        if m['radiant_score'] is None:
            continue
        if len(r_picks) != 5 or len(d_picks) != 5:
            if len(heroes) == 10:
                r_picks, d_picks = heroes[:5], heroes[5:]
            else:
                continue
        a = acc.get(m['match_id'], [None] * 10)
        row = {
            'match_id': m['match_id'],
            'start_time': pd.to_datetime(m['start_time'], unit='s'),
            'patch': m['patch'],
            'leagueid': m['leagueid'],
            'league_name': m['league_name'],
            'tier': m['tier'],
            'series_id': m['series_id'],
            'series_type': m['series_type'],
            'radiant_team_id': m['radiant_team_id'],
            'dire_team_id': m['dire_team_id'],
            'radiant_team': teams.get(m['radiant_team_id']),
            'dire_team': teams.get(m['dire_team_id']),
            'radiant_win': bool(m['radiant_win']),
            'duration': m['duration'],
            'radiant_kills': m['radiant_score'],
            'dire_kills': m['dire_score'],
            'total_kills': m['radiant_score'] + m['dire_score'],
            'has_draft_order': len(pb) > 0,
            'first_pick_radiant': bool(picks) and picks[0]['team'] == 0,
        }
        for i in range(5):
            row[f'r_hero{i+1}'] = r_picks[i]
            row[f'd_hero{i+1}'] = d_picks[i]
        row['r_bans'] = [p['hero_id'] for p in bans if p['team'] == 0]
        row['d_bans'] = [p['hero_id'] for p in bans if p['team'] == 1]
        for i in range(10):
            row[f'acc{i}'] = a[i] if i < len(a) else None
            row[f'sh{i}'] = heroes[i] if len(heroes) == 10 else None
        rows.append(row)
    df = pd.DataFrame(rows).sort_values('start_time').reset_index(drop=True)
    df.to_parquet(DATA / 'matches.parquet')
    return df


if __name__ == '__main__':
    df = build()
    print(df.shape)
    print(df['patch'].value_counts().sort_index())
    print(df['tier'].value_counts())
    print('drafts with order:', int(df['has_draft_order'].sum()))
    print(df[['duration', 'total_kills']].describe().round(1))
    print(df.groupby('patch')[['duration', 'total_kills', 'radiant_win']].mean().round(3))
