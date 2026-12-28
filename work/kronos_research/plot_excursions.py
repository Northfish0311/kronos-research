"""Build the self-contained ETH review from the verified spot and signal archives."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
SERIES = ROOT / "outputs/kronos-series-20261227"
EXCURSIONS = SERIES / "19_excursions"
BARRIERS = SERIES / "21_barriers"
RULES = ("hold", "stop2", "stop2_take2", "stop2_take3")
H = timedelta(hours=1)


def rows(path, digest=None):
    if digest is None:
        check = json.loads((path.parent / "verification.json").read_text(encoding="utf-8"))
        assert check["passed"]
        digest = check["files"][path.name]
    assert sha256(path.read_bytes()).hexdigest() == digest
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def payload():
    check = json.loads((BARRIERS / "verification.json").read_text(encoding="utf-8"))
    bars = {}
    for key, folder in [("original", "kronos-two-year-2026-11-02/data"),
                        ("extension", "github-kronos-study-20261225/extension")]:
        for row in rows(ROOT / "outputs" / folder / "ETHUSDT.csv", check["ohlc_sha256"][key]):
            t = datetime.fromisoformat(row["timestamp"])
            assert t not in bars
            bars[t] = [float(row[k]) for k in ("open", "high", "low", "close")]

    exits = {(r["issued_at"], r["rule"]): r for r in rows(BARRIERS / "windows.csv")
             if r["bound"] == "conservative"}
    assert len(exits) == 53*len(RULES)
    events = []
    for r in rows(EXCURSIONS / "windows.csv"):
        if r["asset"] != "ETHUSDT" or r["direction"] != "down":
            continue
        t = datetime.fromisoformat(r["issued_at"])
        path = [bars[t+i*H] for i in range(1, 120)]
        assert bars[t-H][-1] == float(r["anchor"]) and bars[t][-1] == float(r["reference"])
        assert path[-1][-1] == float(r["actual"]) and t+120*H == datetime.fromisoformat(r["due"])
        assert max(x[1] for x in path) == float(r["high"]) and min(x[2] for x in path) == float(r["low"])
        rules = []
        for rule in RULES:
            x = exits[r["issued_at"], rule]
            assert x["phase"] == r["phase"] and float(x["entry"]) == float(r["reference"])
            assert x["ambiguous"] == "False" and x["at_open"] == "False"
            assert float(x["raw1024"]) < float(x["anchor"]) and float(x["actual"]) == float(r["actual"])
            h = int(x["hour"]) - 1  # Hours after the delayed entry, NOT after the forecast.
            price = float(x["exit"])
            assert 1 <= h <= 119 and path[h-1][2] <= price <= path[h-1][1]
            rules.append(dict(h=h, kind=x["event"], price=price,
                              pnl=[float(x["net_pct"]), float(x["double_pct"])]))
        events.append(dict(t=int(t.timestamp()*1000), phase=r["phase"], hit=int(r["anchor_hit"]),
                           anchor=float(r["anchor"]), forecast=float(r["raw1024"]),
                           entry=float(r["reference"]), final=float(r["actual"]),
                           mae=float(r["mae_pct"]), mfe=float(r["mfe_pct"]), path=path, rules=rules))

    assert len(events) == 20 and sum(x["hit"] for x in events) == 17
    assert sum(x["hit"] for x in events if x["rules"][1]["kind"] == "stop") == 9
    assert len({x["t"] for x in events}) == 20
    scores = [s for s in rows(BARRIERS / "scores.csv")
              if s["bound"] == "conservative" and s["signal"] == "raw1024"]
    assert len(scores) == 12
    for s in scores:
        subset = [x for x in events if s["phase"] in ("combined", x["phase"])]
        assert len(subset) == int(s["trades"])
        for i, (avg, wins) in enumerate([("mean_net_pct", "wins"), ("mean_double_pct", "double_wins")]):
            values = [x["rules"][RULES.index(s["rule"])]["pnl"][i] for x in subset]
            assert isclose(mean(values), float(s[avg]), abs_tol=1e-10)
            assert sum(v > 0 for v in values) == int(s[wins])
    events.sort(key=lambda x: x["t"])
    assert [x["phase"] for x in events] == ["early"] * 9 + ["recent"] * 11
    assert sum(x["rules"][1]["kind"] == "stop" for x in events) == 12
    return events


def monthly():
    """The newer panel stays separate from the original interactive cases."""
    out = {}
    for r in rows(SERIES/"20_history/down.csv"):
        if r["asset"]=="ETHUSDT" and r["lookback"]=="1024":
            out[r["group"]] = r
    lines = []
    for key,label in (("all","五年全组"),("no_16_18","去掉原复盘重叠期"),
                      ("no_03_09_16_18","再去掉旧开发和月度标签")):
        r = out[key]
        def pct(k):
            return f'{float(r[k]):.1f}%' if r[k] else "—"
        hits = int(r["down_hits"])
        count = int(r["down_signals"])
        lines.append(f'<tr><th scope="row">{label}</th><td>{int(r["dates"])}</td>'
                     f'<td>{hits}/{count}</td><td>{pct("hit_pct")}</td><td>{pct("unconditional_pct")}</td></tr>')
    return "".join(lines)


def render_html():
    data = json.dumps(payload(), separators=(",", ":"), allow_nan=False)
    return PAGE.replace("__DATA__", data).replace("__MONTHS__",monthly()).encode("utf-8")


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>ETH 看跌信号复盘 · Kronos</title>
<style>
:root{--ink:#162f40;--muted:#536b7d;--line:#d9e2e5;--bg:#eff3f4;--blue:#205aa8;--good:#00735d;--bad:#b43e2e}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:26px 26px 36px}button,select,input{font:inherit;color:inherit;cursor:pointer}
button,select{border:1px solid var(--line);background:white;border-radius:7px;padding:6px 11px;white-space:nowrap}
button:hover,select:hover{border-color:var(--blue);background:#f3f7fc}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #579ae4;outline-offset:2px}
h1,h2,p{margin:0}h1{font-size:clamp(25px,3vw,35px);letter-spacing:-.025em}h2{font-size:18px}small,.note{font-size:13px;color:var(--muted)}
.row,.brand,.tools,.legend{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.row,.brand{justify-content:space-between}
.brand{font-size:12px;font-weight:650;letter-spacing:.1em;color:var(--muted);margin-bottom:18px}.brand b{color:var(--ink)}
header{margin-bottom:15px}header p{color:var(--muted);margin-top:6px}header p strong{color:var(--ink)}
.switch{display:inline-flex;border-radius:9px;padding:3px;background:#dfe7eb}
.switch button{font-size:13px;border-color:transparent;background:transparent}.switch button[aria-pressed=true]{background:white;box-shadow:0 1px 4px #162f4020;font-weight:650}
section{padding:20px 22px;background:white;border:1px solid var(--line);border-radius:14px;margin-top:16px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);margin-top:16px;background:#132f41;color:white;border-radius:12px;padding:18px 0}
.cards div{padding:0 22px}.cards div+div{border-left:1px solid #436071}.cards b{font-size:26px;display:block;line-height:1.25}.cards small{color:#c2d8e2}
.cards div:last-child b{color:#ffd4a1}.good{color:var(--good)}.bad{color:var(--bad)}
#dates{display:grid;grid-template-columns:repeat(20,minmax(0,1fr));gap:4px;min-height:42px;margin:16px 0}
#dates button{position:relative;display:grid;place-items:center;font-size:12px;height:46px;border-radius:5px;padding:0;background:#f6f8fa;overflow:hidden}
#dates button[aria-pressed=true]{background:#e5effe;box-shadow:inset 0 0 0 1px var(--blue);border-color:var(--blue);font-weight:700;color:var(--blue)}
#dates i{height:5px;width:100%;position:absolute;bottom:0}#dates i.good{background:#159681}#dates i.bad{background:#db6a51}
.panel{display:grid;grid-template-columns:minmax(0,1fr) 276px;gap:26px}
#chart{display:block;width:100%;height:300px;touch-action:pan-y;cursor:crosshair;overflow:hidden}
.legend{font-size:12px;color:var(--muted);gap:14px}.legend span:before{content:'';display:inline-block;width:14px;height:3px;background:var(--blue);margin:0 6px 3px 0}.legend .range:before{height:9px;margin-bottom:0;background:#b2cfee}
#readout{font-size:13px;min-height:22px;margin-top:6px}.scrub{display:flex;align-items:center;gap:10px;font-size:12px;color:var(--muted)}
input{accent-color:var(--blue);min-width:10px;flex:1;margin:6px 0;height:21px}
aside{border-left:1px solid var(--line);padding-left:22px}aside .note{margin-top:6px}
#rules{display:grid;gap:7px;margin-top:12px}#rules button{display:grid;grid-template-columns:auto 1fr;align-items:center;gap:2px 6px;text-align:left;padding:9px 12px;font-size:14px}
#rules button[aria-pressed=true]{background:#f1f6ff;border-color:var(--blue);box-shadow:inset 3px 0 var(--blue)}
#rules b{font-size:16px;text-align:right}#rules small{grid-column:1/-1;font-size:12px}
#prices{display:grid;grid-template-columns:repeat(6,1fr);border-top:1px solid var(--line);padding-top:15px;margin-top:15px;gap:12px}
#prices b{display:block;font-size:16px}#story{padding:12px 14px;background:#f2f6f9;color:#304d63;border-radius:7px;margin-top:15px;font-size:14px}
table{width:100%;border-collapse:collapse;text-align:right;margin:12px 0;font-size:14px}th,td{border-top:1px solid var(--line);padding:11px 9px}
th{font-weight:550;font-size:13px}th:first-child,td:first-child{text-align:left}td small{margin-left:10px;display:inline-block;min-width:37px}
tr.active{background:#f1f6ff}td button{padding:0;font-size:14px;background:none;border:0;color:var(--blue)}
footer{padding:16px 3px 0;font-size:13px;color:var(--muted)}summary{font-weight:600;cursor:pointer}details p{margin-top:7px}
@media(max-width:910px){.panel{grid-template-columns:1fr;gap:15px}aside{border:0;padding:0}#rules{grid-template-columns:1fr 1fr}#prices{grid-template-columns:repeat(3,1fr)}
#dates{grid-template-columns:repeat(10,minmax(0,1fr))}#dates button{height:37px}.cards div{padding:0 15px}.cards small{font-size:12px}}
@media(max-width:650px){body{font-size:14px}main{padding:17px 10px 28px}section{padding:15px 12px}.brand{font-size:10px}.cards{grid-template-columns:1fr 1fr;padding:14px 0;row-gap:15px}.cards div:nth-child(3){border:0}.cards b{font-size:22px}
#dates button{font-size:10px;height:34px}#dates{gap:3px}#chart{height:250px}.tools{gap:5px}button,select{padding:6px 9px}#rules button{display:block;padding:9px 10px;font-size:13px;white-space:normal}#rules b,#rules small{display:block;text-align:left}#readout{min-height:41px}
#prices small{font-size:11px}#prices b{font-size:14px}.legend{gap:7px}th,td{font-size:12px;padding:9px 3px}td small{display:block;margin-left:0;font-size:11px}
td button{font-size:12px;white-space:normal;text-align:left}#story{font-size:13px}h2{font-size:16px}}
</style>
</head>
<body><main>
<div class="brand"><b>KRONOS　/　研究 19–21</b><span>ETHUSDT　·　北京时间</span></div>
<header>
<div class="row"><h1>ETH 看跌信号复盘</h1>
<div class="switch" id="cost" aria-label="交易成本"><button>标准成本</button><button>双倍成本</button></div></div>
<p>在原复盘的 53 个日期里，1,024 小时模型给出 20 次看跌信号。<strong>17 次方向正确，其中 9 次在到期前触及 2% 止损。</strong></p>
</header>
<noscript>请在浏览器里启用 JavaScript 查看离线图表。</noscript>
<div class="cards" id="cards"></div>
<section>
<h2>换一批日期，结果如何？</h2>
<p class="note">2022 至 2026 年每月 15 日取样，按最长输入排除两个有缺口的月份。下表比较看跌信号命中率和同组全部日期实际下跌的比例。三行逐层筛选，样本不能相加。</p>
<table aria-label="五年月度验证"><thead><tr><th>历史范围</th><th>日期数</th><th>命中/看跌</th><th>命中率</th><th>下跌占比</th></tr></thead><tbody>__MONTHS__</tbody></table>
<p class="note">重叠按五日目标区间判断。这里仍是历史回放。下方逐次图表只展示原来的 20 次，不能把 17/20 直接当成未来胜率。</p>
</section>
<section>
<div class="row"><div><h2>逐次回放</h2><div class="note" id="dateHint"></div></div>
<div class="tools"><button id="prev" aria-label="上一次">←</button><select id="pick" aria-label="预测时间"></select><button id="next" aria-label="下一次">→</button></div></div>
<div id="dates" aria-label="按时间选择窗口"></div>
<div class="panel">
<div><div class="row"><b id="plotTitle"></b><div class="legend"><span>收盘</span><span class="range">高低区间</span>USDT</div></div>
<svg id="chart" role="img" aria-label="入场后 119 小时的 ETH 现货高低价与收盘价"></svg>
<div id="readout"></div><label class="scrub">入场<input type="range" min="0" max="119" value="0" id="hour" aria-label="入场后的小时数">119 小时</label>
</div>
<aside><div class="row"><h2>本次退出规则</h2><small>模拟净收益</small></div>
<div id="rules"></div><p class="note" id="exitInfo" aria-live="polite"></p></aside>
</div>
<div id="prices"></div><div id="story"></div>
</section>
<section>
<div class="row"><h2>四种退出规则对照</h2><small id="summaryNote"></small></div>
<table><thead><tr><th>退出规则</th><th>早期 9 笔</th><th>近期 11 笔</th><th>全部 20 笔</th><th>去掉最佳一笔</th></tr></thead><tbody id="scores"></tbody></table>
<p class="note">单元格显示每笔平均净收益和盈利笔数。早期为 2025 年 1 月至 2026 年 7 月，近期为 2026 年 8 月至 12 月。各规则分别剔除自己收益最高的一笔。</p>
</section>
<footer><details open><summary>数据与模拟口径</summary>
<p>历史探索，未实盘下单。Kronos-mini 读取最近 1,024 根小时线，64 条路径的第 120 小时均价低于预测时的锚点价即判跌。到期价低于锚点价算方向正确。样本已在前序实验中使用，无法据此推断未来收益。</p>
<p>用币安 ETHUSDT 现货行情模拟固定名义空头。预测一小时后以该小时收盘价为入场参考，之后逐根检查 119 根小时线。图中涨跌代表币价变化，空头在价格下跌时获利。离场后的行情只供对照，最大逆向和顺向幅度均按完整 119 小时相对入场价计算。</p>
<p>止损和目标均以入场参考价为基准。开盘越界按开盘价，否则按先触及的理论价成交。同一小时内先后不明时按先止损处理，这 20 次没有此类歧义。标准成本按开平仓各收 0.10% 手续费和 0.05% 滑点，双倍时两项同时翻倍。未计借币、资金费、基差、强平及成交深度，未模拟真实合约。</p>
</details></footer></main>
<script>
'use strict';
const data=__DATA__;
const $=id=>document.getElementById(id), H=3600000;
const names=['持有到期','仅止损 2%','止损 2% · 目标 2%','止损 2% · 目标 3%'];
const types={stop:'止损',target:'止盈',expiry:'到期'}, money=x=>x.toFixed(2);
const stamp=(r,h=0)=>new Date(r.t+(h+8)*H).toISOString().slice(0,16).replace('T',' ');
const num=x=>(x>0?'+':'')+x.toFixed(2)+'%', tone=x=>x>=0?'good':'bad';
const pnl=(r,j)=>r.rules[j].pnl[cost], phase=r=>r.phase==='early'?'早期':'近期';
const active=(test)=>' aria-pressed="'+test+'"';
const fmt=x=>'<b class="'+tone(x)+'">'+num(x)+'</b>';
let idx=0, rule=1, cost=0, hour=0, pointerHour;
function overview(){
  const winners=j=>data.filter(r=>pnl(r,j)>0).length;
  $('cards').innerHTML=[['17 / 20','到期方向正确'],[winners(0)+' / 20','持有到期盈利'],[winners(1)+' / 20','仅设 2% 止损盈利'],['12 / 20','持有期间触及 2% 止损线']]
    .map(([x,y])=>'<div><b>'+x+'</b><small>'+y+'</small></div>').join('');
  function cell(list,j,drop){
    const a=list.map(r=>pnl(r,j)).sort((x,y)=>x-y);
    if(drop)a.pop();
    return '<td>'+fmt(a.reduce((s,x)=>s+x,0)/a.length)+'<small>'+a.filter(x=>x>0).length+'/'+a.length+'</small></td>';
  }
  $('scores').innerHTML=names.map((n,j)=>'<tr class="'+(j===rule?'active':'')+'"><td><button data-rule="'+j+'"'+active(j===rule)+'>'+n+'</button></td>'+
    cell(data.slice(0,9),j)+cell(data.slice(9),j)+cell(data,j)+cell(data,j,true)+'</tr>').join('');
  $('summaryNote').textContent=(cost?'双倍':'标准')+'成本 · 每笔平均 / 盈利笔数';
  [...$('cost').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===cost));
}
function draw(){
  const r=data[idx], e=r.rules[rule], chart=$('chart');
  const W=Math.max(240,chart.clientWidth), height=chart.clientHeight, left=45, right=W-10, top=23, bottom=height-28;
  const refs=[[1,'入场','#536b7d']];
  if(rule>0)refs.push([1.02,'止损','#b43e2e']);
  if(rule>1)refs.push([rule===2 ? .98 : .97,'目标','#00735d']);
  const levels=refs.map(v=>r.entry*v[0]);
  const hi=Math.max(...levels,...r.path.map(p=>p[1])), lo=Math.min(...levels,...r.path.map(p=>p[2]));
  const margin=(hi-lo)*.08, x=h=>left+h*(right-left)/119, y=p=>top+(hi+margin-p)*(bottom-top)/(hi-lo+2*margin);
  const line=(a,b,c,d,color,dash='')=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
  const label=(a,b,t,c='#536b7d',align='start')=>'<text x="'+a+'" y="'+b+'" fill="'+c+'" font-size="11" text-anchor="'+align+'">'+t+'</text>';
  let s='';
  for(let k=0;k<=4;k++){
    const p=lo+(hi-lo)*k/4;
    s+=line(left,y(p),right,y(p),'#e2e8ef')+label(left-6,y(p)+4,p.toFixed(0),undefined,'end');
  }
  for(const h of [0,24,48,72,96,119]){
    s+=label(x(h),height-7,h?h+'h':'入场',undefined,!h?'start':h===119?'end':'middle');
  }
  const path=r.path.map((v,i)=>[x(i+1),...v.slice(1).map(y)]);
  if(e.h<119)s+='<rect x="'+x(e.h)+'" y="'+top+'" width="'+(right-x(e.h))+'" height="'+(bottom-top)+'" fill="#edf1f5" opacity=".65"/>';
  const width=Math.max(1,(right-left)/119*.8);
  s+='<g stroke-width="'+width+'">'+path.map(([u,h,l])=>line(u,h,u,l,'#b2cfee')).join('')+'</g>';
  s+='<polyline fill="none" stroke="#205aa8" stroke-width="1.9" points="'+x(0)+','+y(r.entry)+' '+path.map(v=>v[0]+','+v[3]).join(' ')+'"/>';
  let previous=0;
  refs.sort((a,b)=>b[0]-a[0]).forEach(([m,t,c])=>{
    const v=y(m*r.entry), at=Math.max(previous+16,v);
    s+=line(left,v,right,v,c,'5 4')+'<rect x="'+left+'" y="'+(at-8)+'" width="30" height="16" fill="white" opacity=".88"/>'+label(left+3,at+4,t,c);
    previous=at;
  });
  const color=e.kind==='stop'?'#b43e2e':e.kind==='target'?'#00735d':'#162f40';
  s+=line(x(e.h),top,x(e.h),bottom,color,'3 3')+label(x(e.h),15,types[e.kind]+' · 第 '+e.h+' 小时',color,e.h>85?'end':e.h<34?'start':'middle');
  s+='<circle r="5" cx="'+x(e.h)+'" cy="'+y(e.price)+'" fill="'+color+'" stroke="white" stroke-width="2"/>';
  chart.setAttribute('viewBox','0 0 '+W+' '+height);
  chart.innerHTML=s+'<g id="cursor"></g>';
  pointerHour=ev=>Math.max(0,Math.min(119,Math.round(119*(ev.clientX-chart.getBoundingClientRect().left-left)/(right-left))));
  draw.cursor=h=>{
    const bar=r.path[h-1], p=h?bar[3]:r.entry;
    $('cursor').innerHTML=line(x(h),top,x(h),bottom,'#294863','1 3')+'<circle r="3.5" fill="#205aa8" cx="'+x(h)+'" cy="'+y(p)+'"/>';
    $('readout').textContent=h?stamp(r,h).slice(5)+'–'+stamp(r,h+1).slice(11)+'　高 '+money(bar[1])+'　低 '+money(bar[2])+'　收 '+money(p):stamp(r,1)+'　入场 '+money(p);
    $('hour').value=h;hour=h;
  };
  draw.cursor(hour);
}
function render(){
  const r=data[idx],e=r.rules[rule];
  $('pick').value=idx;
  $('dateHint').textContent='第 '+(idx+1)+' / 20 次 · '+phase(r)+'　下方色条按所选规则显示净盈亏，绿盈红亏';
  $('dates').innerHTML=data.map((d,i)=>{
    const t=stamp(d)+' · '+names[rule]+' '+num(pnl(d,rule));
    return '<button data-index="'+i+'" title="'+t+'" aria-label="'+t+'"'+active(idx===i)+'>'+(i+1)+'<i class="'+tone(pnl(d,rule))+'"></i></button>';
  }).join('');
  $('plotTitle').textContent=stamp(r,1).slice(0,10)+' 入场后行情';
  $('rules').innerHTML=names.map((n,j)=>'<button data-rule="'+j+'"'+active(rule===j)+'>'+n+fmt(pnl(r,j))+'<small>'+types[r.rules[j].kind]+' · 第 '+r.rules[j].h+' 小时</small></button>').join('');
  $('exitInfo').textContent=(e.kind==='expiry'?stamp(r,120):stamp(r,e.h)+'–'+stamp(r,e.h+1).slice(11))+' '+types[e.kind]+'价 '+money(e.price)+(e.h<119?'。灰底为退出后走势。':'。');
  $('prices').innerHTML=[['预测时锚点',money(r.anchor)],['模型预测价',r.forecast.toFixed(4)],['入场参考价',money(r.entry)],['实际到期价',money(r.final)],['最大逆向涨幅',num(r.mae)],['最大顺向跌幅',num(-r.mfe)]]
    .map(([a,b])=>'<div><small>'+a+'</small><b>'+b+'</b></div>').join('');
  const held=pnl(r,0),stopped=r.rules[1].kind==='stop';
  $('story').innerHTML='到期时 ETH 较锚点变动 '+num(100*(r.final/r.anchor-1))+'，方向判断'+(r.hit?'正确':'失误')+'。'+
    (stopped?'入场后第 '+r.rules[1].h+' 小时触及 2% 止损线。':'持有期间未触及 2% 止损线。')+
    '持有到期 '+fmt(held)+'，仅设 2% 止损 '+fmt(pnl(r,1))+'。';
  overview();draw();
}
function choose(i,j){idx=(i+data.length)%data.length;rule=j;hour=data[idx].rules[j].h;render()}
$('pick').innerHTML=data.map((r,i)=>'<option value="'+i+'">'+stamp(r)+' 预测</option>').join('');
$('pick').onchange=e=>choose(+e.target.value,rule);
$('prev').onclick=()=>choose(idx-1,rule);
$('next').onclick=()=>choose(idx+1,rule);
$('dates').onclick=e=>{const b=e.target.closest('button');if(b){choose(+b.dataset.index,rule);$('dates').children[idx].focus({preventScroll:true})}};
for(const id of ['rules','scores'])$(id).onclick=e=>{
  const b=e.target.closest('button');if(!b)return;
  choose(idx,+b.dataset.rule);$(id).querySelector('button[aria-pressed=true]').focus({preventScroll:true});
};
[...$('cost').children].forEach((b,i)=>b.onclick=()=>{cost=i;render()});
$('hour').oninput=e=>draw.cursor(+e.target.value);
$('chart').onpointermove=e=>draw.cursor(pointerHour(e));
$('chart').onpointerdown=e=>draw.cursor(pointerHour(e));
window.addEventListener('resize',draw);
choose(0,1);
</script></body></html>
'''


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    output = ROOT / "docs/eth-review.html"
    output.write_bytes(render_html())
    print(output.name, output.stat().st_size, "bytes")
