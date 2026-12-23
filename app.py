"""Local web UI: python app.py  ->  http://localhost:8765"""
import json
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import live
import model

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
BUNDLE = model.load_bundle()
BUNDLE2 = model.load_bundle('tier2') if (model.DATA / model.PROFILES['tier2']['file']).exists() else None
LIVE = live.load_live_bundle() if (model.DATA / 'live_model.pkl').exists() else None
STATE = BUNDLE['state']
TEAMS = sorted({n for b in (BUNDLE, BUNDLE2) if b for tid, n in b['teams'].items() if n and len(b['state'].form[tid]) >= 3})
HEROES = sorted(model.HEROES.values())
GAMES_TTL = 60
_games = {'key': None, 't': 0.0, 'rows': None}
_games_lock = threading.Lock()


def live_games(all_leagues, use_market):
    key = (all_leagues, use_market)
    with _games_lock:
        if _games['key'] == key and time.time() - _games['t'] < GAMES_TTL:
            return _games['rows'], int(time.time() - _games['t'])
        rows = live.predict_games(BUNDLE, LIVE, live.live_games(None if all_leagues else (live.TIER2_LIVE if BUNDLE2 else ('main',))), use_market, BUNDLE2)
        _games.update(key=key, t=time.time(), rows=rows)
        return rows, 0

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dota Predictor</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1b1f24;--muted:#6b7280;--line:#e5e7eb;--rad:#2e8b57;--dire:#c0392b;--acc:#2563eb}
@media(prefers-color-scheme:dark){:root{--bg:#0f1216;--card:#181c22;--fg:#e6e8eb;--muted:#9aa3ad;--line:#2a3037;--rad:#3fbf7f;--dire:#e4584a;--acc:#60a5fa}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;padding:16px}
h1{font-size:20px;margin:0 0 12px}h2{font-size:14px;margin:0 0 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.grid{display:grid;gap:16px;grid-template-columns:1fr 1fr;max-width:1100px;margin:0 auto}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
label{display:block;font-size:12px;color:var(--muted);margin:8px 0 3px}
input,select{width:100%;padding:8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font-size:14px}
.row{display:flex;gap:8px}.row>*{flex:1}
button{padding:10px 16px;border:0;border-radius:6px;background:var(--acc);color:#fff;font-size:15px;cursor:pointer;margin-top:12px}
button.sec{background:transparent;color:var(--acc);border:1px solid var(--acc)}
.rad{color:var(--rad)}.dire{color:var(--dire)}
.big{font-size:34px;font-weight:600}.sub{color:var(--muted);font-size:13px}
.bar{height:14px;border-radius:7px;background:var(--dire);overflow:hidden;margin:8px 0}.bar>div{height:100%;background:var(--rad)}
.err{color:var(--dire);margin-top:10px}.full{grid-column:1/-1}
table{width:100%;border-collapse:collapse;font-size:14px}td{padding:4px 0;border-top:1px solid var(--line)}td:last-child{text-align:right}
</style></head><body>
<h1>Dota 2 pro match predictor <span class="sub" id="asof"></span></h1>
<div class="card" style="max-width:1100px;margin:0 auto 16px"><h2>Live games (tier 1, tier 2, qualifiers) <span class="sub" id="gnote"></span></h2>
 <div class="sub" style="margin-bottom:6px"><label style="display:inline"><input type="checkbox" id="gall" style="width:auto" onchange="games()"> all league games</label>
  &nbsp; <label style="display:inline"><input type="checkbox" id="gmk" style="width:auto" checked onchange="games()"> Polymarket blend</label>
  &nbsp; <a href="#" onclick="games(true);return false">refresh</a> · auto-refresh every 60s · feed is ~15 min behind the stream</div>
 <table id="gt" style="width:100%"></table></div>
<div class="grid">
<form class="card" id="f" onsubmit="return go(event)">
 <div class="row"><div><label class="rad">Radiant team</label><input list="teams" name="radiant" required placeholder="Team Spirit"></div>
 <div><label class="dire">Dire team</label><input list="teams" name="dire" required placeholder="Xtreme Gaming"></div></div>
 <div class="row"><div id="rh"></div><div id="dh"></div></div>
 <div class="row"><div><label>Series</label><select name="bo"><option value="1">Bo1</option><option value="2">Bo2</option><option value="3" selected>Bo3</option><option value="5">Bo5</option></select></div>
 <div><label>Game #</label><input name="game" type="number" min="1" max="5" value="1"></div>
 <div><label>First pick</label><select name="first_pick"><option value="radiant">Radiant</option><option value="dire">Dire</option></select></div></div>
 <div class="row"><div><label>Event tier</label><select name="tier"><option value="main">Tier 1 event</option><option value="qual">Tier 1 qualifier</option><option value="tier2">Tier 2 league</option></select></div>
 <div><label>OpenDota league id (optional)</label><input name="league" type="number" placeholder="20208"></div></div>
 <div class="row"><div><label>Market odds: P(Radiant wins), 0-1 (optional)</label><input name="odds" type="number" step="0.001" min="0" max="1" placeholder="0.62"></div>
 <div style="flex:0 0 auto;align-self:flex-end"><button type="button" class="sec" onclick="go(null,true)">Fetch Polymarket</button></div></div>
 <button type="submit" id="btn">Predict</button><div class="err" id="err"></div>
 <details id="livebox" style="margin-top:14px"><summary>Live state (in-game update)</summary>
 <div class="row"><div><label>Minute</label><input name="minute" type="number" min="1" max="120" placeholder="20"></div>
  <div><label>Radiant net-worth lead (gold)</label><input name="gold" type="number" step="100" placeholder="-3500"></div>
  <div><label>Radiant XP lead (optional)</label><input name="xp" type="number" step="100"></div></div>
 <div class="row"><div><label class="rad">Radiant kills</label><input name="kr" type="number" min="0" value="0"></div>
  <div><label class="dire">Dire kills</label><input name="kd" type="number" min="0" value="0"></div>
  <div><label class="rad">Radiant towers lost</label><input name="tr" type="number" min="0" max="11" value="0"></div>
  <div><label class="dire">Dire towers lost</label><input name="td" type="number" min="0" max="11" value="0"></div></div>
 <div class="row"><div><label class="rad">Radiant rax lost</label><input name="xr" type="number" min="0" max="6" value="0"></div>
  <div><label class="dire">Dire rax lost</label><input name="xd" type="number" min="0" max="6" value="0"></div>
  <div><label class="rad">Roshan kills Radiant</label><input name="rr" type="number" min="0" value="0"></div>
  <div><label class="dire">Roshan kills Dire</label><input name="rd" type="number" min="0" value="0"></div></div>
 <div class="row"><div style="flex:0 0 auto"><button type="button" class="sec" onclick="feed()">Fetch live state</button></div>
  <div style="flex:0 0 auto"><button type="button" onclick="goLive()">Predict live</button></div></div>
 <div class="sub" id="livenote"></div></details>
</form>
<div>
 <div class="card"><h2>Win probability</h2><div class="big"><span class="rad" id="pr">—</span> <span class="sub">vs</span> <span class="dire" id="pd">—</span></div>
  <div class="bar"><div id="bar" style="width:50%"></div></div><div class="sub" id="winsub"></div></div>
 <div class="card" style="margin-top:16px"><h2>Duration</h2><div class="big" id="dur">—</div><div class="sub" id="dursub"></div></div>
 <div class="card" style="margin-top:16px"><h2>Kills</h2><div class="big" id="kills">—</div><div class="sub" id="killsub"></div>
  <table id="kt"></table></div>
 <div class="card" style="margin-top:16px;display:none" id="livecard"><h2 id="livehead">Live update</h2>
  <div class="big"><span class="rad" id="lpr">—</span> <span class="sub">vs</span> <span class="dire" id="lpd">—</span></div>
  <div class="bar"><div id="lbar" style="width:50%"></div></div>
  <div class="sub" id="ldur"></div><div class="sub" id="lkills"></div></div>
</div>
</div>
<datalist id="teams"></datalist><datalist id="heroes"></datalist>
<script>
const $=s=>document.querySelector(s);
fetch('/meta').then(r=>r.json()).then(m=>{
  $('#teams').innerHTML=m.teams.map(t=>`<option value="${t}">`).join('');
  $('#heroes').innerHTML=m.heroes.map(h=>`<option value="${h}">`).join('');
  $('#asof').textContent='model as of '+m.as_of;
  for(const [id,side,cls] of [['#rh','r','rad'],['#dh','d','dire']]){
    $(id).innerHTML=[1,2,3,4,5].map(i=>`<label class="${cls}">${side=='r'?'Radiant':'Dire'} pick ${i}</label><input list="heroes" name="${side}${i}" placeholder="${i==1?'leave empty = pre-draft':''}">`).join('');
  }
  try{const s=JSON.parse(localStorage.getItem('dp_form')||'null');if(s)for(const k in s){const e=document.forms.f.elements[k];if(e)e.value=s[k];}}catch(e){}
});
async function go(ev,pm){
  if(ev)ev.preventDefault();
  const fd=new FormData(document.forms.f);const o=Object.fromEntries(fd.entries());
  try{localStorage.setItem('dp_form',JSON.stringify(o));}catch(e){}
  const body={radiant:o.radiant,dire:o.dire,r:[1,2,3,4,5].map(i=>o['r'+i]),d:[1,2,3,4,5].map(i=>o['d'+i]),bo:+o.bo,game:+o.game,
    first_pick:o.first_pick,premium:o.tier=='main',tier:o.tier,league:+(o.league||0),odds:o.odds===''?null:+o.odds,pm:!!pm};
  $('#err').textContent='';$('#btn').disabled=true;
  try{
    const r=await fetch('/predict',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
    const d=await r.json(); if(d.error){$('#err').textContent=d.error;return;}
    if(pm&&d.market!=null){document.forms.f.elements.odds.value=d.market.toFixed(3);}
    if(pm&&d.market==null){$('#err').textContent=d.market_source||'no market found';}
    const pct=x=>(100*x).toFixed(1)+'%';
    document.querySelector('h1 span').textContent='model as of '+d.as_of+(d.pre_draft?' · PRE-DRAFT (no heroes)':'');
    $('#pr').textContent=d.radiant+' '+pct(d.p_win);$('#pd').textContent=pct(1-d.p_win)+' '+d.dire;$('#bar').style.width=(100*d.p_win)+'%';
    $('#winsub').textContent=(d.market!=null?`market ${pct(d.market)} · `:'')+`model ${pct(d.p_model)} (draft+form ${pct(d.p_lgb)}, linear ${pct(d.p_lr)}, draft only ${pct(d.p_draft)}, ratings only ${pct(d.p_ratings)})`+(d.market_source?` · ${d.market_source}`:'');
    $('#dur').textContent=d.dur_p50.toFixed(1)+' min';$('#dursub').textContent=`80% band ${d.dur_p10.toFixed(0)}–${d.dur_p90.toFixed(0)} min · over 40: ${pct(d.dur_over)}`;
    $('#kills').textContent=d.kills.toFixed(1);$('#killsub').textContent=`80% band ${d.kills_lo.toFixed(0)}–${d.kills_hi.toFixed(0)} · ${d.kills_rate.toFixed(2)} kills/min`;
    $('#kt').innerHTML=`<tr><td class="rad">${d.radiant}</td><td>${d.kills_radiant.toFixed(1)}</td></tr><tr><td class="dire">${d.dire}</td><td>${d.kills_dire.toFixed(1)}</td></tr>`;
  }catch(e){$('#err').textContent='request failed: '+e;}finally{$('#btn').disabled=false;}
  return false;
}
function body(){const o=Object.fromEntries(new FormData(document.forms.f).entries());
  try{localStorage.setItem('dp_form',JSON.stringify(o));}catch(e){}
  return {o,b:{radiant:o.radiant,dire:o.dire,r:[1,2,3,4,5].map(i=>o['r'+i]),d:[1,2,3,4,5].map(i=>o['d'+i]),bo:+o.bo,game:+o.game,
    first_pick:o.first_pick,premium:o.tier=='main',tier:o.tier,league:+(o.league||0),odds:o.odds===''?null:+o.odds}};}
async function feed(){
  const {o}=body();$('#livenote').textContent='fetching…';
  try{const r=await fetch('/live/feed',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({radiant:o.radiant,dire:o.dire})});
    const d=await r.json();if(d.error){$('#livenote').textContent=d.error;return;}
    const f=document.forms.f.elements,s=d.state;f.minute.value=s.minute;f.gold.value=s.gold_adv;f.kr.value=s.kills_r;f.kd.value=s.kills_d;
    f.tr.value=s.towers_r_lost;f.td.value=s.towers_d_lost;f.xr.value=s.rax_r_lost;f.xd.value=s.rax_d_lost;
    if(d.info.r_heroes&&d.info.r_heroes.length==5){[1,2,3,4,5].forEach(i=>{f['r'+i].value=d.info.r_heroes[i-1];f['d'+i].value=d.info.d_heroes[i-1];});}
    $('#livenote').textContent=`${d.info.source}: ${d.info.radiant} vs ${d.info.dire}, minute ${s.minute}, delay ${d.info.delay||'?'}s (XP lead and Roshan not in this feed)`;
    goLive();
  }catch(e){$('#livenote').textContent='request failed: '+e;}
}
async function goLive(){
  const {o,b}=body();const n=k=>o[k]===''||o[k]==null?null:+o[k];
  b.live={minute:n('minute'),gold:n('gold')||0,xp:n('xp'),kr:n('kr')||0,kd:n('kd')||0,tr:n('tr')||0,td:n('td')||0,xr:n('xr')||0,xd:n('xd')||0,rr:n('rr')||0,rd:n('rd')||0};
  if(b.live.minute==null){$('#livenote').textContent='enter the game minute';return;}
  $('#livenote').textContent='';
  try{const r=await fetch('/live',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(b)});
    const d=await r.json();if(d.error){$('#livenote').textContent=d.error;return;}
    const pct=x=>(100*x).toFixed(1)+'%';$('#livecard').style.display='';
    $('#livehead').textContent=`Live update · minute ${d.minute} (pre-match: win ${pct(d.pre.p_win)}, ${d.pre.dur_p50.toFixed(0)} min, ${d.pre.kills.toFixed(0)} kills)`;
    $('#lpr').textContent=d.pre.radiant+' '+pct(d.p_win);$('#lpd').textContent=pct(1-d.p_win)+' '+d.pre.dire;$('#lbar').style.width=(100*d.p_win)+'%';
    $('#ldur').textContent=`duration ${d.dur_p50.toFixed(1)} min · 80% band ${d.dur_p10.toFixed(0)}–${d.dur_p90.toFixed(0)} · over 40: ${pct(d.dur_over)}`;
    $('#lkills').textContent=`kills ${d.kills.toFixed(1)} · 80% band ${d.kills_lo.toFixed(0)}–${d.kills_hi.toFixed(0)} · ${d.pre.radiant} ${d.kills_radiant.toFixed(1)}, ${d.pre.dire} ${d.kills_dire.toFixed(1)} · ${d.kills_rate.toFixed(2)} kills/min from here`;
  }catch(e){$('#livenote').textContent='request failed: '+e;}
}
let GAMES=[];
async function games(force){
  const q=`/live/games?all=${$('#gall').checked?1:0}&market=${$('#gmk').checked?1:0}${force?'&force=1':''}`;
  $('#gnote').textContent='· fetching…';
  try{const r=await fetch(q);const d=await r.json();if(d.error){$('#gnote').textContent='· '+d.error;return;}
    GAMES=d.games;const pct=x=>(100*x).toFixed(0)+'%';
    $('#gnote').textContent=`· ${d.games.length} game${d.games.length==1?'':'s'} · updated ${d.age}s ago`;
    if(!d.games.length){$('#gt').innerHTML='<tr><td class="sub">no live league games on the OpenDota feed right now</td></tr>';return;}
    $('#gt').innerHTML='<tr class="sub"><th>league</th><th>game</th><th>min</th><th>gold</th><th>kills</th><th>win (pre → live)</th><th>duration</th><th>over 40</th><th>kills</th><th></th></tr>'+
      d.games.map((g,i)=>{const s=g.state,p=g.pre,l=g.live;
        if(g.error)return `<tr><td>${g.league}</td><td><span class="rad">${g.radiant}</span> vs <span class="dire">${g.dire}</span></td><td colspan="7" class="sub">${g.error}</td></tr>`;
        const win=l?`<span class="rad">${pct(p.p_win)} → <b>${pct(l.p_win)}</b></span>`:`<span class="rad">${pct(p.p_win)}</span>`;
        const mk=p.market!=null?` <span class="sub">(mkt ${pct(p.market)}${g.game_no?' g'+g.game_no:''})</span>`:'';
        const over=l?`${pct(p.dur_over)} → <b>${pct(l.dur_over)}</b>`:pct(p.dur_over);
        const dur=l?`${p.dur_p50.toFixed(0)} → <b>${l.dur_p50.toFixed(0)}</b> <span class="sub">(${l.dur_p10.toFixed(0)}–${l.dur_p90.toFixed(0)})</span>`:`${p.dur_p50.toFixed(0)} <span class="sub">(${p.dur_p10.toFixed(0)}–${p.dur_p90.toFixed(0)})</span>`;
        const k=l?`${p.kills.toFixed(0)} → <b>${l.kills.toFixed(0)}</b> <span class="sub">(${l.kills_lo.toFixed(0)}–${l.kills_hi.toFixed(0)})</span>`:`${p.kills.toFixed(0)} <span class="sub">(${p.kills_lo.toFixed(0)}–${p.kills_hi.toFixed(0)})</span>`;
        return `<tr><td>${g.league}${g.tier!='main'?' <span class="sub">['+g.tier+']</span>':''}</td><td><span class="rad">${p.radiant}</span> vs <span class="dire">${p.dire}</span>${p.pre_draft?' <span class="sub">pre-draft</span>':''}</td>
          <td>${s.minute}</td><td>${s.gold_adv>0?'+':''}${s.gold_adv}</td><td>${s.kills_r}–${s.kills_d}</td><td>${win}${mk}</td><td>${dur}</td><td>${over}</td><td>${k}</td>
          <td><a href="#" onclick="loadGame(${i});return false">load</a></td></tr>`;}).join('');
  }catch(e){$('#gnote').textContent='· request failed: '+e;}
}
function loadGame(i){const g=GAMES[i],f=document.forms.f.elements,s=g.state,p=g.pre;
  f.radiant.value=p.radiant;f.dire.value=p.dire;f.game.value=g.game_no||1;f.tier.value=['main','qual','tier2'].includes(g.tier)?g.tier:'qual';f.league.value=g.league_id||'';
  f.odds.value=p.market!=null?p.market.toFixed(3):'';
  [1,2,3,4,5].forEach(j=>{f['r'+j].value=g.r_heroes[j-1]||'';f['d'+j].value=g.d_heroes[j-1]||'';});
  f.minute.value=s.minute;f.gold.value=s.gold_adv;f.xp.value='';f.kr.value=s.kills_r;f.kd.value=s.kills_d;f.tr.value=s.towers_r_lost;f.td.value=s.towers_d_lost;
  f.xr.value=s.rax_r_lost;f.xd.value=s.rax_d_lost;f.rr.value=0;f.rd.value=0;$('#livebox').open=true;
  go().then(()=>goLive());window.scrollTo({top:$('#livecard').offsetTop,behavior:'smooth'});}
games();setInterval(games,60000);
</script></body></html>"""


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    if hasattr(o, 'item'):
        return _clean(o.item())
    return o


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json'):
        data = body.encode() if isinstance(body, str) else json.dumps(_clean(body)).encode()
        self.send_response(code)
        self.send_header('content-type', ctype + '; charset=utf-8')
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/meta':
            return self._send(200, {'teams': TEAMS, 'heroes': HEROES, 'as_of': f'{BUNDLE["as_of"]:%Y-%m-%d}'})
        if self.path == '/':
            return self._send(200, PAGE, 'text/html')
        if self.path.startswith('/live/games'):
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            if q.get('force', ['0'])[0] == '1':
                _games['t'] = 0.0
            try:
                rows, age = live_games(q.get('all', ['0'])[0] == '1', q.get('market', ['1'])[0] == '1')
                return self._send(200, {'games': rows, 'age': age})
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                return self._send(500, {'error': f'{type(e).__name__}: {e}'})
        self._send(404, {'error': 'not found'})

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        if self.path not in ('/predict', '/live', '/live/feed'):
            return self._send(404, {'error': 'not found'})
        try:
            q = json.loads(self.rfile.read(int(self.headers.get('content-length', 0)) or 0) or b'{}')
            if self.path == '/live/feed':
                state, info = live.feed(q['radiant'], q['dire'])
                return self._send(200, {'state': state, 'info': info})
            tier = q.get('tier') or ('main' if q.get('premium') else 'qual')
            bundle = BUNDLE2 if BUNDLE2 is not None and tier in ('tier2', 'qual') else BUNDLE
            out = model.predict_match(bundle, q['radiant'], q['dire'], q['r'], q['d'], q.get('bo', 3), q.get('game', 1),
                                      q.get('first_pick', 'radiant'), tier == 'main', q.get('league', 0),
                                      q.get('odds'), q.get('pm', False), tier=tier)
            if self.path == '/live':
                if LIVE is None:
                    raise ValueError('no live model: run `python live.py train` and restart')
                v = q['live']
                state = live.live_state(int(v['minute']), v.get('gold') or 0, v.get('xp'), None, int(v.get('kr') or 0), int(v.get('kd') or 0),
                                        int(v.get('tr') or 0), int(v.get('td') or 0), int(v.get('xr') or 0), int(v.get('xd') or 0),
                                        int(v.get('rr') or 0), int(v.get('rd') or 0))
                res = live.predict_live(LIVE, out, state)
                out.pop('_features')
                res['pre'] = out
                return self._send(200, res)
            out.pop('_features')
            self._send(200, out)
        except (ValueError, KeyError) as e:
            self._send(400, {'error': str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {'error': f'{type(e).__name__}: {e}'})

    def log_message(self, fmt, *args):
        print(fmt % args, file=sys.stderr)


if __name__ == '__main__':
    print(f'{len(TEAMS)} teams, {len(HEROES)} heroes; serving on http://localhost:{PORT}', file=sys.stderr)
    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
