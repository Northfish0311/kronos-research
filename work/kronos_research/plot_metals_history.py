"""Deterministic, self-contained Chinese report for the study 29 archive."""
import csv
from datetime import datetime, timedelta
from html import escape
import json
from math import isfinite


ASSETS = {"XAUUSD": "黄金", "XAGUSD": "白银", "pooled": "金银等权"}
METHODS = ("flat", "raw", "calibrated")
ERAS = ("2014-2017", "2018-2020", "2021-2023", "2024-2026")
YEARS = tuple(str(y) for y in range(2014, 2027))
GROUPS = ("earlier", "reused", "all", "joint_clean") + ERAS + YEARS


def _read(path, labels):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for field in row.keys() - set(labels):
                if not row[field]:
                    row[field] = None
                    continue
                x = float(row[field])
                if not isfinite(x):
                    raise ValueError((path.name, field))
                row[field] = int(x) if x.is_integer() else x
            yield row


def _utc(value):
    dt = datetime.fromisoformat(value)
    if dt.utcoffset() != timedelta(0):
        raise ValueError("Expected UTC dates")
    return dt.strftime("%Y-%m-%d %H:%M")


def _archive(folder):
    protocol = json.loads((folder / "protocol.json").read_bytes())
    scores = {k: {s: {} for s in ASSETS} for k in GROUPS}
    for row in _read(folder / "scores.csv", ("group", "symbol", "method")):
        rec = scores[row.pop("group")][row.pop("symbol")]
        method = row.pop("method")
        if method in rec or method not in METHODS:
            raise ValueError("Duplicate or unknown score")
        rec[method] = row
    pairs = {}
    for row in _read(folder / "windows.csv", ("symbol", "group", "issue", "due")):
        i, sym = row.pop("index"), row.pop("symbol")
        group = row.pop("group")
        lo, hi = protocol["groups"][group]
        issue, due = _utc(row.pop("issue")), _utc(row.pop("due"))
        clean, offset = row.pop("joint_clean"), row.pop("schedule_error_hours")
        shared = dict(issue=issue, due=due, group=group, clean=clean, offset=offset)
        pair = pairs.setdefault(i, dict(shared, values={}))
        if (group not in ("earlier", "reused") or not lo <= i <= hi or issue >= due or sym in pair["values"]
                or any(pair[k] != v for k, v in shared.items())):
            raise ValueError(("Mismatched window", i))
        pair["values"][sym] = row
    lo, hi = protocol["groups"]["all"]
    if sorted(pairs) != list(range(lo, hi + 1)):
        raise ValueError("Expected a contiguous paired sample")
    records = [pairs[i] for i in sorted(pairs)]
    for i, r in enumerate(records):
        if (set(r["values"]) != set(protocol["symbols"])
                or (i and records[i-1]["due"] != r["issue"])):
            raise ValueError("Missing metal or non-contiguous dates")
    for key, methods in scores.items():
        if key in YEARS + ERAS:
            count = sum(key[:4] <= r["issue"][:4] <= key[-4:] for r in records)
        elif key == "joint_clean":
            count = sum(r["clean"] for r in records if r["group"] == "earlier")
        else:
            count = sum(key == "all" or key == r["group"] for r in records)
        for sym, result in methods.items():
            if set(result) != set(METHODS) or not all(r["n"] == count for r in result.values()):
                raise ValueError(("Unexpected group coverage", key, sym))
    return scores, records


def render_html(folder):
    """Return a UTF-8 page requiring no server or third-party libraries."""
    scores, pairs = _archive(folder)
    early = scores["earlier"]
    passed = [name for method, name in (("raw", "原始预测"), ("calibrated", "滚动校准"))
              if all(early[s][method]["ci_hi"] < 0 and early[s][method]["delta"] < 0
                     for s in ("XAUUSD", "XAGUSD"))]
    decision = ("、".join(passed) + "通过了两种金属的历史误差筛选，仍需独立前瞻验证。"
                if passed else "没有一种方法同时通过黄金和白银的历史误差筛选，保留价格不变基准。")
    fallback = "".join(
        "<tr><th>" + name + "</th>" +
        "".join(f"<td>{early[s][k]['mape']:.3f}%</td>" for k in METHODS) + "</tr>"
        for s, name in ASSETS.items())
    payload = json.dumps(dict(scores=scores, pairs=pairs, years=YEARS, eras=ERAS),
                         ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    start, end = pairs[0]["issue"][:10], pairs[-1]["due"][:10]
    return (_HEAD + f"""
<p>{start} 至 {end} UTC　·　每种金属 {len(pairs)} 个计分窗口</p>
</header>
<main>
<p class="note"><b>主检验</b>　{escape(decision)}筛选要求同一方法在新增的 519 个日期上，两种金属的误差均低于基准，且差值的 95% 区间上限均小于零。</p>
<noscript><h2>新增 519 个日期的终点价格误差</h2>
<table><thead><tr><th>品种</th><th>价格不变</th><th>原始</th><th>校准</th></tr></thead>
<tbody>{fallback}</tbody></table><p>请启用 JavaScript 查看分年图和逐窗对照。</p></noscript>
<script type="application/json" id="archive">{payload.replace("<", chr(92) + "u003c")}</script>
""" + _CONTENT + _SCRIPT).encode("utf-8")


_HEAD = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>黄金与白银 · 十三年历史检验 · Kronos 29</title>
<style>
*{box-sizing:border-box}
:root{--ink:#112f3e;--green:#006e67;--muted:#4c6474;--rule:#dce6e7;--amber:#b65713;--base:#617186}
body{margin:0;color:var(--ink);background:#f2f5f5;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{padding:30px max(4%,calc(50% - 540px));background:var(--ink);color:white;border-bottom:4px solid #d7ad67}
header small{font-weight:600;color:#f2c98a;letter-spacing:3px}header p{color:#d6e2eb;margin:6px 0}
h1{font-size:clamp(26px,4vw,39px);margin:8px 0;letter-spacing:1px}h2{font-size:20px;margin:0}h3{font-size:16px;margin:18px 0 7px}
main{width:min(1080px,92%);margin:18px auto 48px}p{color:var(--muted);margin:6px 0 12px}
.note{font-size:14px;color:#284555;padding:12px 17px;border-left:4px solid var(--green);background:#e4efed}
.row,.switch,.legend{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.row{justify-content:space-between}
button,select{font:inherit;font-size:14px;color:var(--ink);cursor:pointer;border:1px solid #bdcace;background:white;border-radius:7px;min-height:39px;padding:6px 13px}
button:hover,select:hover{border-color:var(--green)}button[aria-pressed=true]{background:var(--green);border-color:var(--green);color:white}
button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #cc7125;outline-offset:3px}
#filters{margin:19px 0 12px}.switch{gap:6px}.switch small{color:var(--muted)}
section{background:white;border:1px solid var(--rule);border-radius:12px;padding:clamp(14px,2.4vw,26px);margin-bottom:16px}
.sub{font-size:13px;color:var(--muted)}#scope{margin-bottom:14px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
th,td{text-align:right;padding:9px 12px;border-bottom:1px solid var(--rule)}
tr>:first-child{text-align:left;padding-left:8px;position:sticky;left:0;background:white}
thead th,thead tr>:first-child{color:var(--muted);background:#f0f5f7;font-size:13px;font-weight:600}
.ink{font-weight:700;font-size:17px}.swatch{display:inline-block;width:11px;height:11px;background:var(--base);margin-right:7px;border-radius:2px}
.raw{background:var(--amber)}.calibrated{background:var(--green)}
.facts{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:17px;padding:13px 16px;background:#f4f8f7;border-radius:8px;color:var(--muted);font-size:13px}
.facts b{font-size:18px;display:block;color:var(--ink)}.legend{font-size:13px;gap:16px}
svg{display:block;width:100%;height:248px;cursor:crosshair;margin-top:8px}
.yearlist{display:flex;gap:8px;flex-wrap:wrap;padding:5px 0}.yearlist button{font-size:13px;min-height:36px;padding:4px 9px}
summary{color:var(--green);cursor:pointer;font-weight:600;padding:7px 0}details{margin-top:10px}
input{width:100%;accent-color:var(--green);margin:15px 0}#detail{margin:12px 0 4px;font-weight:600}
footer{font-size:14px;padding:4px 10px}footer b{color:var(--ink)}
@media(max-width:680px){header{padding:22px 4%}body{font-size:14px}.facts{grid-template-columns:1fr 1fr;padding:12px}th,td{padding:8px}
button,select{font-size:13px;padding:5px 9px}.legend{gap:11px}#filters label{width:100%}#scopeSelect{width:100%}h2{font-size:18px}.note{padding:10px 12px}
.yearlist{gap:6px}.yearlist button{padding:3px 7px}}
@media print{body{background:white}header{background:white;color:var(--ink)}header p,header small{color:var(--muted)}
button,select,input,.yearlist,#filters{display:none}section{break-inside:avoid}td,th{padding:5px;font-size:12px}}
</style>
<body><header><small>KRONOS RESEARCH　 /　 29</small>
<h1>黄金与白银的跨年预测检验</h1>
<p>Kronos-mini　·　400 根输入　·　64 条路径　·　预测后续第 120 根共同小时线</p>"""


_CONTENT = """
<div id="view" hidden>
  <div class="row" id="filters">
    <div class="switch" id="assets" role="group" aria-label="选择品种">
      <button value="XAUUSD">黄金 XAU/USD</button><button value="XAGUSD">白银 XAG/USD</button><button value="pooled">金银等权</button>
    </div>
    <label><select id="scopeSelect" aria-label="选择样本分组"></select></label>
  </div>
  <section>
    <h2 id="sample"></h2><p id="scope" class="sub"></p>
    <div class="scroll"><table><thead><tr><th>方法</th><th>终点 MAPE</th><th>较基准差值</th><th>差值的 95% 区间</th>
      <th>误差更小 / 总数</th><th class="dir">方向命中 / 有方向</th><th class="dir">同期猜涨命中</th></tr></thead><tbody id="scores"></tbody></table></div>
    <p class="sub" id="method"></p>
    <div id="diagnostics"></div>
  </section>
  <section>
    <div class="row"><h2 id="chartTitle"></h2>
      <div class="switch" id="mode" role="group" aria-label="选择图表指标">
        <button value="delta">较基准差值</button><button value="mape">终点误差</button></div>
    </div>
    <p class="sub" id="caption"></p>
    <div class="legend" id="legend"></div>
    <svg id="chart" role="img" aria-label="按发出年份比较三种方法的终点价格误差"></svg>
    <div class="yearlist" id="eras" role="group" aria-label="选择年份或分段"></div>
    <details><summary>展开 13 年与 4 个阶段的对照表</summary>
      <div class="scroll"><table><thead><tr><th>发出年份</th><th>窗口数</th><th>价格不变</th><th>原始预测</th>
        <th>滚动校准</th><th>原始差值</th><th>校准差值</th></tr></thead><tbody id="annual"></tbody></table></div>
    </details>
  </section>
  <section>
    <div class="row"><h2>逐窗复核</h2><label>发出日期　<select id="date"></select></label></div>
    <input type="range" min="0" id="cursor" aria-label="逐个查看所选样本的窗口">
    <div id="detail" aria-live="polite"></div>
    <div class="scroll"><table><thead><tr><th>品种</th><th>实际涨跌</th><th>原始预测</th><th>校准预测</th><th>系数</th>
      <th>基准误差</th><th>原始误差</th><th>校准误差</th><th>原始 90% 区间</th></tr></thead><tbody id="returns"></tbody></table></div>
    <p class="sub" id="quality"></p>
  </section>
</div>
<footer><b>读图说明</b>
<p>终点 MAPE 是绝对预测误差除以实际到期价格后的平均百分比。差值为模型误差减去价格不变误差，以百分点计。负值表示改善。方向只统计明确预测涨跌的窗口，猜涨对照使用相同日期。</p>
<p>从金银共有的 76,852 个小时中选取 636 个连续且目标期不重叠的窗口。前 8 个只为校准提供初始数据，最后不足 120 根的 99 根不计分。每种金属独立使用已到期历史校准，系数为零时退回价格不变，仍纳入误差计算。</p>
<p>按发出日期配对，每 4 个窗口为一个循环区组，重采样 10,000 次。区间跨零时，本次样本无法确认改善。年度、阶段和剔除时间差的对比用于诊断，未做多重比较校正。</p>
<p>所有时间均为 UTC。共同交易时钟跳过休市和单边缺少的小时，模型仅根据前四周估计未来交易时段。样本是历史回放，可能与预训练期重叠，未评估实盘盈亏。</p>
</footer></main>"""


_SCRIPT = """
<script>
const el = id=>document.getElementById(id);
const {scores,pairs,years,eras} = JSON.parse(el('archive').textContent);
const assets = {XAUUSD:'黄金',XAGUSD:'白银',pooled:'金银等权'};
const names = {flat:'价格不变',raw:'原始预测',calibrated:'滚动校准'};
const groups = {earlier:'主检验 · 新增历史',reused:'复用 · 第 28 项',all:'全部日期',joint_clean:'主检验 · 剔除时间差'};
const titles = key=>groups[key] || key.replace('-', ' – ')+' 年';
const select = el('scopeSelect'), slider = el('cursor'), dates = el('date');
const fmt = (x,d=3)=>x.toFixed(d)+'%';
const signed = x=>(x>0?'+':'')+x.toFixed(3);
const pct = x=>fmt(x*100,2);
const swatch = m=>'<span><i class="swatch '+m+'"></i>'+names[m]+'</span>';
let symbol = 'XAUUSD', metric = 'delta', filtered = [];
for (const key of [...Object.keys(groups), ...eras, ...years])
  select.add(new Option(titles(key)+'　'+scores[key].pooled.flat.n+' 窗',key));
function buttons(id, active, choose) {
  for (const btn of el(id).querySelectorAll('button')) {
    btn.setAttribute('aria-pressed',btn.value===active);
    btn.onclick=()=>choose(btn.value);
  }
}
function pickGroup(g) {select.value=g; refresh();}
for (const key of [...eras,...years]) {
  const b=document.createElement('button'); b.value=key; b.textContent=key.replace('-','–'); el('eras').append(b);
}
function drawChart() {
  const svg=el('chart'), width=svg.clientWidth;
  const delta=metric==='delta', methods=delta?['raw','calibrated']:Object.keys(names);
  const colors={flat:'#617186',raw:'#b65713',calibrated:'#006e67'};
  el('chartTitle').textContent=assets[symbol]+' · 全期逐年比较';
  el('caption').textContent=(delta?'差值单位为百分点，零线以下优于基准。':'纵轴为终点 MAPE，越低越好。')+
    '按发出年份汇总，点击年份可切换上方评分和下方明细。';
  el('legend').innerHTML=methods.map(swatch).join('');
  const values=years.flatMap(y=>methods.map(m=>scores[y][symbol][m][metric]));
  const lo=Math.min(...values,0), hi=Math.max(...values,0);
  const gap=(hi-lo||1)/4, order=Math.pow(10,Math.floor(Math.log10(gap)));
  const step=Math.ceil(gap/order)*order;
  const a=Math.floor(lo/step), b=Math.max(a+1,Math.ceil(hi/step));
  const skip=width<500?2:1, dx=(width-58)/years.length;
  const y=v=>220-198*(v/step-a)/(b-a), x=i=>49+dx*i;
  const parts=[];
  const group=select.value;
  years.forEach((year,i)=>{
    if (!groups[group] && group.slice(0,4)<=year && year<=group.slice(-4))
      parts.push('<rect fill="#e1f3f0" x="'+x(i)+'" y="15" width="'+dx+'" height="227"/>');
  });
  for(let j=a;j<=b;j++) {
    const line=y(j*step);
    parts.push('<path stroke="'+(j?'#dce6e7':'#5e7180')+'" d="M49 '+line+' H'+(width-9)+'"/>',
      '<text text-anchor="end" x="44" y="'+(line+4)+'">'+Number((j*step).toFixed(5))+(delta?'':'%')+'</text>');
  }
  years.forEach((year,i)=>{
    const w=.78*dx/methods.length;
    methods.forEach((m,k)=>{
      const v=scores[year][symbol][m][metric], h=Math.abs(y(v)-y(0));
      parts.push('<rect x="'+(x(i)+dx*.11+k*w)+'" width="'+(w*.9)+'" y="'+Math.min(y(0),y(v))+'" height="'+h+'" fill="'+colors[m]+'"><title>'+
        year+' · '+names[m]+' '+(delta?signed(v)+' 个百分点':fmt(v))+'</title></rect>');
    });
    if (i%skip===0) parts.push('<text x="'+(x(i)+dx/2)+'" y="240" text-anchor="middle">'+year+'</text>');
  });
  svg.innerHTML='<g font-size="11" fill="#485e71">'+parts.join('')+'</g>';
  svg.onclick=e=>{
    const idx=Math.floor((e.clientX-svg.getBoundingClientRect().left-49)/dx);
    if (years[idx]) pickGroup(years[idx]);
  };
}
function showWindow() {
  const i=Number(slider.value), p=filtered[i];
  dates.selectedIndex=i;
  el('detail').textContent=(i+1)+' / '+filtered.length+'　'+p.issue+' → '+p.due+' UTC　'+(p.group==='earlier'?'新增历史':'复用存档');
  const keys=symbol==='pooled'?['XAUUSD','XAGUSD']:[symbol];
  el('returns').innerHTML=keys.map(k=>{
    const r=p.values[k];
    return '<tr><th>'+assets[k]+'</th>'+[pct(r.realized),pct(r.raw),pct(r.calibrated),r.scale.toFixed(2),
      fmt(r.flat_error),fmt(r.raw_error),fmt(r.calibrated_error),pct(r.q05)+' 至 '+pct(r.q95)].map(x=>'<td>'+x+'</td>').join('')+'</tr>';
  }).join('');
  const excluded=Object.values(p.values).reduce((s,v)=>s+v.context_extra+v.target_extra,0);
  el('quality').textContent='预计与实际到期相差 '+Math.abs(p.offset)+' 小时。回看和目标期合计剔除 '+excluded+' 个单边时点。';
}
function refresh() {
  const g=select.value, rows=scores[g][symbol], n=rows.flat.n, pooled=symbol==='pooled';
  const previous=filtered[Number(slider.value)]?.issue;
  filtered=pairs.filter(r=>g==='all'||g===r.group||(g==='joint_clean'&&r.group==='earlier'&&r.clean)||
    (!groups[g]&&g.slice(0,4)<=r.issue.slice(0,4)&&r.issue.slice(0,4)<=g.slice(-4)));
  const intro={earlier:'新增的早期历史是主检验。',reused:'复用第 28 项的原始预测，基于更长的已到期历史重新校准。',all:'含第 28 项已看过的日期，仅作描述。',
    joint_clean:'仅保留回看与目标时段内金银交易小时完全一致的主检验窗口。沿用原校准系数。'};
  el('sample').textContent=assets[symbol]+' · '+titles(g)+'　'+n+' 窗';
  const reused=filtered.filter(r=>r.group==='reused').length;
  el('scope').textContent=filtered[0].issue.slice(0,10)+' 至 '+filtered.at(-1).due.slice(0,10)+'　'+
    (intro[g]||('按发出日期选取，其中 '+reused+' 个日期复用了第 28 项的预测。'));
  for (const th of document.querySelectorAll('.dir')) th.hidden=pooled;
  el('scores').innerHTML=Object.keys(names).map(m=>{
    const r=rows[m], flat=m==='flat', ci=flat||r.ci_lo==null?'—':'['+signed(r.ci_lo)+', '+signed(r.ci_hi)+']';
    const call=v=>r.calls?v+' / '+r.calls:'—';
    const extra=pooled?'':'<td>'+call(r.hits)+'</td><td>'+call(r.always_up)+'</td>';
    return '<tr><th>'+swatch(m)+'</th><td class="ink">'+fmt(r.mape)+'</td><td>'+(flat?'基准':signed(r.delta))+
      '</td><td>'+ci+'</td><td>'+(flat?'—':r.wins+' / '+n)+'</td>'+extra+'</tr>';
  }).join('');
  el('method').textContent=(pooled?'每个日期先平均两种金属的误差，每个日期权重相同。':'')+
    '差值及其区间以百分点计。负值代表误差降低。'+(rows.raw.ci_lo==null?'本分组不估计区间。':'');
  const facts=pooled?[]:[['原始 90% 区间覆盖率',fmt(rows.raw.coverage*100,1)],['平均区间宽度',rows.raw.width.toFixed(2)+' 个百分点'],
    ['校准系数中位数',rows.calibrated.median_scale.toFixed(3)],['系数归零的窗口',rows.calibrated.zero_scale+' / '+n]];
  el('diagnostics').innerHTML=pooled?'':'<div class="facts">'+facts.map(([t,v])=>'<div>'+t+'<b>'+v+'</b></div>').join('')+'</div>';
  el('annual').innerHTML=[...eras,...years].map(key=>{
    const v=scores[key][symbol];
    return '<tr><th>'+titles(key)+'</th><td>'+v.flat.n+'</td>'+Object.keys(names).map(m=>'<td>'+fmt(v[m].mape)+'</td>').join('')+
        '<td>'+signed(v.raw.delta)+'</td><td>'+signed(v.calibrated.delta)+'</td></tr>';
  }).join('');
  buttons('assets',symbol,v=>{symbol=v;refresh();});
  buttons('mode',metric,v=>{metric=v;refresh();});
  buttons('eras',g,pickGroup);
  dates.replaceChildren(...filtered.map((r,i)=>new Option(r.issue.slice(0,10),i)));
  const current=filtered.findIndex(r=>r.issue===previous);
  slider.max=n-1;
  slider.value=current===-1?n-1:current;
  drawChart(); showWindow();
}
el('view').hidden=false;
select.onchange=refresh;
slider.oninput=showWindow;
dates.onchange=()=>{slider.value=dates.value;showWindow();};
window.addEventListener('resize',drawChart);
refresh();
</script></body></html>
"""
