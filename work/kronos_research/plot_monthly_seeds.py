"""Offline interactive comparison of study 25, using only the frozen windows."""
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/kronos-series-20261227/25_monthly_seeds"
ASSETS = ("ETHUSDT", "BTCUSDT")
LOOKBACKS = ("400", "1024")


def load_panel():
    audit = json.loads((BASE / "verification.json").read_text(encoding="utf-8"))
    raw = (BASE / "windows.csv").read_bytes()
    assert audit["passed"] and sha256(raw).hexdigest() == audit["files"]["windows.csv"]
    panels = {asset: {} for asset in ASSETS}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        issued = datetime.fromisoformat(row["issued_at"])
        assert issued.utcoffset() == timedelta(0)
        assert issued == datetime(issued.year, issued.month, 15, 12, tzinfo=timezone.utc)
        assert datetime.fromisoformat(row["due"]) == issued + timedelta(hours=120)
        month = issued.strftime("%Y-%m")
        n = row["lookback"]
        a, entry, actual, net = (float(row[k]) for k in ("anchor", "entry", "actual", "short_pct"))
        prices = [float(row[k]) for k in ("s0", "s1", "s2", "pooled3")]
        assert all(isfinite(v) and v > 0 for v in [a, entry, actual, *prices])
        assert isclose(net, 100*(.9995*.999 - actual/entry*1.0005*1.001), abs_tol=1e-9, rel_tol=0)
        assert isclose(mean(prices[:3]), prices[3], abs_tol=1e-9, rel_tol=0)
        signs = [(p > a) - (p < a) for p in prices]
        assert int(row["disagreement"]) == int(len(set(signs[:3])) > 1)
        assert int(row["changed"]) == int(signs[3] != signs[0])
        assert int(row["down_votes"]) == signs[:3].count(-1)
        overlap = int(row["overlap_16_18"])
        assert overlap >= 0 and n in LOOKBACKS
        values = dict(anchor=a, entry=entry, actual=actual, net=net, overlap=overlap)
        record = panels[row["asset"]].setdefault(month, values.copy())
        assert n not in record and all(record[k] == v for k, v in values.items())
        record[n] = prices

    months = {f"{y}-{m:02}" for y in range(2022, 2027) for m in range(1, 13)} - {"2022-01", "2023-04"}
    for panel in panels.values():
        assert set(panel) == months and sum(r["overlap"] == 0 for r in panel.values()) == 46
        assert all(set(LOOKBACKS) <= r.keys() for r in panel.values())
    assert all(panels["BTCUSDT"][k]["overlap"] == panels["ETHUSDT"][k]["overlap"] for k in months)
    return panels


def render_html():
    if not __debug__:
        raise RuntimeError("Run without -O")
    data = json.dumps(load_panel(), allow_nan=False, sort_keys=True, separators=(",", ":"))
    return PAGE.replace("__PANEL__", data).encode("utf-8")


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Kronos · 五年月度预测复测</title>
<style>
:root{--ink:#172f42;--muted:#526879;--rule:#dce3e7;--accent:#006864;--pale:#e7f5f1;--warm:#9a4909;--gold:#fff1dd}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f7;color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:26px}
h1,h2,p{margin:0}
h1{font-size:clamp(24px,3vw,32px);letter-spacing:-.025em}
h2{font-size:18px}
small,.note,footer{font-size:13px;color:var(--muted)}
.tag{color:var(--accent);font-size:12px;font-weight:bold;letter-spacing:.13em}
.row,nav,.switch,.picker{display:flex;gap:8px;align-items:center}
.row{justify-content:space-between}
.row,nav{flex-wrap:wrap}
nav{gap:14px}
.switch{padding:3px;border-radius:9px;background:#dfe8eb;gap:2px}
button,select{font:inherit;font-size:14px;color:inherit;background:white;border:1px solid var(--rule);border-radius:6px;cursor:pointer;padding:5px 10px}
button:hover,select:hover{outline:1px solid var(--accent)}
button:focus-visible,select:focus-visible{outline:3px solid #2b69b4;outline-offset:1px}
.switch button{background:transparent;border:none}
.switch button[aria-pressed=true]{background:white;font-weight:bold;box-shadow:0 1px 3px #1232}
#base{display:grid;grid-template-columns:repeat(3,1fr);color:white;background:var(--ink);margin:18px 0 14px;border-radius:12px;padding:16px 0}
#base div{padding:0 22px}
#base div+div{border-left:1px solid #496073}
#base small{display:block;color:#c5dce5}
#base b{font-size:clamp(19px,2.6vw,26px)}
section,article{background:white;border-radius:12px;border:1px solid var(--rule);padding:16px 20px;min-width:0}
section{margin-top:14px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
table{border-collapse:collapse;width:100%;margin:8px 0;text-align:right}
th,td{padding:5px 8px;border-bottom:1px solid var(--rule)}
th{font-size:14px;font-weight:normal}
thead th{color:var(--muted);font-size:13px}
th:first-child{text-align:left}
th:not(:first-child),td{white-space:nowrap;width:33%}
.pooled,.stats :is(td,th):last-child{background:var(--pale);color:var(--accent);font-weight:650}
#calendar{display:grid;grid-template-columns:42px repeat(12,1fr);gap:4px;margin:12px 0;text-align:center;align-items:center}
#calendar button,#calendar span{padding:5px 0;border:none;border-radius:5px;line-height:1.5}
#calendar button{background:#edf3f7;font-weight:bold}
#calendar button.diff{background:var(--gold);color:var(--warm)}
#calendar button[aria-pressed=true]{color:white;background:var(--accent)}
#calendar span{background:#f7f8f9;color:#718391}
#calendar small{font-size:12px}
#quote{margin:15px 0 8px;border-top:1px solid var(--rule);padding-top:12px}
#quote b{font-weight:650}
.readout{margin-top:12px}
footer{margin:14px 2px 0}
@media(max-width:940px){
.grid{grid-template-columns:1fr;gap:10px}
}
@media(max-width:760px){
main{padding:18px 11px}
#base div{padding:0 9px}
#base b{font-size:18px}
section,article{padding:12px}
th,td{padding:5px 4px;font-size:13px}
.stats td{white-space:normal}
#calendar{grid-template-columns:32px repeat(12,1fr);gap:2px}
#calendar button{font-size:12px}
}
@media(max-width:580px){
#base{grid-template-columns:1fr;gap:6px;padding:12px 4px}
#base div{display:flex;align-items:center;justify-content:space-between}
#base div+div{border:none}
#calendar{display:none}
#legend{display:none}
.picker{gap:4px}
.picker button{padding:4px 8px}
table :is(td,th){font-size:12px}
}
</style></head><body><main>
<p class="tag">KRONOS　/　研究 25　·　2022–2026</p>
<header class="row">
<h1>五年月度预测复测</h1>
<nav aria-label="比较范围">
<div class="switch" role="group" aria-label="币种" id="asset">
<button data-value="ETHUSDT">ETH</button><button data-value="BTCUSDT">BTC</button>
</div>
<div class="switch" role="group" aria-label="日期范围" id="scope">
<button data-value="main">主样本 46 个月</button><button data-value="all">全部 58 个月</button>
</div>
</nav></header>
<p class="note">Kronos-mini 每月 15 日 12:00 UTC 预测五天后的价格。每个回看长度跑三批，每批 64 条路径，合并价取 192 个终点的均值。</p>
<div id="base" aria-live="polite"></div>
<div id="summary" class="grid"></div>
<p class="note readout">MAPE 是预测误差绝对值除以实际价后的平均百分比，越小越好。方向以发出时的锚点价为准。看跌命中只统计看跌日期，上方的实际下跌占比覆盖所选全部日期。价格不变基线不判断方向。</p>
<section>
<div class="row">
<h2>逐月对比</h2>
<div class="picker">
<button id="prev" aria-label="上一个月度样本">←</button>
<select id="month" aria-label="发出月份"></select>
<button id="next" aria-label="下一个月度样本">→</button>
</div></div>
<div id="calendar" role="group" aria-label="各月合并预测方向"></div>
<p id="legend" class="note">每格左、右箭头分别表示 400 和 1,024 小时的合并方向，↑ 涨、↓ 跌、＝ 持平。浅橙色表示两个回看长度方向不同，深绿表示选中。× 为数据缺口，· 为主样本排除的月份。</p>
<div id="quote" aria-live="polite"></div>
<div id="detail" class="grid"></div>
</section>
<footer>
<p>每月仅取一个日期。2022 年 1 月、2023 年 4 月有数据缺口。主样本另排除与第 16、18 项五日目标重叠的 12 个月。这里的复测使用已知历史，重复采样不会增加市场观察次数。</p>
<p>仅在预测低于锚点时模拟等额空单。发出 1 小时后按收盘价入场，第 120 小时离场。每边手续费 0.10%、滑点 0.05%，忽略借币、资金费和强平。每笔盈亏按固定名义金额计，日期均值含空仓。</p>
</footer>
<noscript>请在浏览器启用 JavaScript 查看离线数据。</noscript>
</main><script>
'use strict';
const data=__PANEL__, lengths=['400','1024'], $=id=>document.getElementById(id);
const pct=(v,d=2)=>v.toFixed(d)+'%', signed=(v,d=2)=>(v>0?'+':'')+pct(v,d);
const direction=(v,r)=>Math.sign(v-r.anchor), arrow=v=>v>0?'↑':v<0?'↓':'＝';
const avg=v=>v.reduce((a,x)=>a+x,0)/v.length;
const rate=(k,n)=>n?k+' / '+n+' · '+pct(100*k/n,1):'—';
const mape=(rows,fn)=>pct(avg(rows.map(r=>100*Math.abs(fn(r)/r.actual-1))),3);
const label=n=>n==='400'?'400 小时':'1,024 小时';
let asset='ETHUSDT', scope='main', dates=[], current='';
function stats(rows,n,i){
  const prediction=r=>r[n][i], d=r=>direction(prediction(r),r);
  const down=rows.filter(r=>d(r)<0), net=down.map(r=>r.net);
  const hits=rows.filter(r=>d(r)*direction(r.actual,r)>0).length;
  return [
    mape(rows,prediction),
    rate(hits,rows.length),
    rate(down.filter(r=>r.actual<r.anchor).length,down.length),
    rate(net.filter(x=>x>0).length,net.length),
    net.length?signed(avg(net)):'—',
    signed(net.reduce((a,x)=>a+x,0)/rows.length)
  ];
}
function compare(rows,n){
  const before=stats(rows,n,0), pooled=stats(rows,n,3);
  const metrics=['价格 MAPE','方向正确','看跌命中','空单盈利','每笔平均盈亏','日期平均盈亏'];
  const split=rows.filter(r=>new Set(r[n].slice(0,3).map(x=>direction(x,r))).size>1).length;
  const flips=rows.filter(r=>direction(r[n][0],r)!==direction(r[n][3],r)).length;
  return '<article><h2>'+label(n)+'</h2><table class="stats"><thead><tr><th>指标</th><th>原批 64 路</th><th>合并 192 路</th></tr></thead><tbody>'+
    metrics.map((name,i)=>'<tr><th scope="row">'+name+'</th><td>'+before[i]+'</td><td>'+pooled[i]+'</td></tr>').join('')+
    '</tbody></table><p class="note">三批方向有分歧 '+split+' 次，合并后相对原批变向 '+flips+' 次。</p></article>';
}
function calendar(){
  const panel=data[asset];
  let html='<small>年份</small>';
  for(let m=1;m<=12;m++)html+='<small>'+m+' 月</small>';
  for(let y=2022;y<=2026;y++){
    html+='<small>'+y+'</small>';
    for(let m=1;m<=12;m++){
      const key=y+'-'+String(m).padStart(2,'0'), r=panel[key];
      if(!r||!dates.includes(key)){
        html+='<span title="'+key+(r?' 与旧目标重叠">·':' 行情缺口">×')+'</span>';
        continue;
      }
      const [a,b]=lengths.map(n=>arrow(direction(r[n][3],r)));
      const title=key+' · 400 小时 '+a+' · 1,024 小时 '+b;
      html+='<button aria-label="'+title+'" title="'+title+'" class="'+(a!==b?'diff':'')+
        '" data-key="'+key+'">'+a+b+'</button>';
    }
  }
  $('calendar').innerHTML=html;
}
function details(r,n){
  const names=['原批','复测一','复测二','合并'];
  const mark=x=>arrow(direction(x,r))+' '+signed(100*(x/r.anchor-1),4);
  return '<div><h2>'+label(n)+'</h2><table><thead><tr><th>批次</th><th>预测价</th><th>相对锚点</th></tr></thead><tbody>'+
    r[n].map((x,i)=>'<tr class="'+(i===3?'pooled':'')+'"><th scope="row">'+names[i]+'</th><td>'+x.toFixed(4)+
      '</td><td>'+mark(x)+'</td></tr>').join('')+'</tbody></table>'+
    '<p class="note">合并预测'+(r[n][3]<r.anchor?'触发模拟空单，盈亏 '+signed(r.net)+'。':'未触发模拟空单。')+'</p></div>';
}
function choose(key){
  current=key;
  $('month').value=key;
  for(const b of $('calendar').querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.key===key);
  const r=data[asset][key];
  $('quote').innerHTML='<b>'+asset+'　'+key+'-15 → '+key+'-20</b>　'+(r.overlap?'与旧目标重叠':'与第 16、18 项目标无重叠')+
    '<p>锚点 '+r.anchor.toFixed(2)+'　入场参考 '+r.entry.toFixed(2)+'　实际到期 <b>'+r.actual.toFixed(2)+
    ' USDT（'+signed(100*(r.actual/r.anchor-1))+'）</b></p>';
  $('detail').innerHTML=lengths.map(n=>details(r,n)).join('');
}
function refresh(){
  const panel=data[asset];
  dates=Object.keys(panel).filter(k=>scope==='all'||!panel[k].overlap);
  const rows=dates.map(k=>panel[k]);
  const cards=[[asset+' · 月度样本',rows.length+' 个日期'],['价格不变 MAPE',mape(rows,r=>r.anchor)],
    ['实际下跌占比',rate(rows.filter(r=>r.actual<r.anchor).length,rows.length)]];
  $('base').innerHTML=cards.map(([k,v])=>'<div><small>'+k+'</small><b>'+v+'</b></div>').join('');
  $('summary').innerHTML=lengths.map(n=>compare(rows,n)).join('');
  $('month').innerHTML=dates.map(k=>'<option value="'+k+'">'+k+'</option>').join('');
  calendar();
  for(const [id,value] of [['asset',asset],['scope',scope]]){
    for(const b of $(id).children)b.setAttribute('aria-pressed',b.dataset.value===value);
  }
  choose(dates.includes(current)?current:dates[0]);
}
for(const b of $('asset').children)b.onclick=()=>{asset=b.dataset.value;refresh()};
for(const b of $('scope').children)b.onclick=()=>{scope=b.dataset.value;refresh()};
$('calendar').onclick=e=>{if(e.target.dataset.key)choose(e.target.dataset.key)};
$('month').onchange=e=>choose(e.target.value);
for(const [id,offset] of [['prev',-1],['next',1]]){
  $(id).onclick=()=>choose(dates[(dates.indexOf(current)+offset+dates.length)%dates.length]);
}
refresh();
</script></body></html>
'''


if __name__ == "__main__":
    output = ROOT / "docs/monthly-seeds.html"
    output.write_bytes(render_html())
    print(output.name, output.stat().st_size, "bytes")
