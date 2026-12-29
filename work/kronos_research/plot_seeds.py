"""Render study 23 as a self-contained, offline ETH seed stability explorer."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/kronos-series-20261227/23_seeds"
METHODS = ("flat", "raw400", "s0", "s1", "s2", "pooled3")


def payload():
    manifest = json.loads((BASE / "verification.json").read_text(encoding="utf-8"))
    assert manifest["passed"] and manifest["matched"] == 53

    def rows(name):
        path = BASE / name
        assert sha256(path.read_bytes()).hexdigest() == manifest["files"][name]
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    dates = []
    for r in rows("windows.csv"):
        t = datetime.fromisoformat(r["issued_at"])
        assert t.utcoffset() == timedelta(0) and datetime.fromisoformat(r["due"]) == t + timedelta(hours=120)
        a = float(r["anchor"])
        n = 5 if abs(float(r["s0"])/a - 1) <= .003 else 3
        batch = [float(r[f"s{i}"]) for i in range(n)]
        for k in range(3, n+1, 2):
            signs = {(x > a) - (x < a) for x in batch[:k]}
            assert int(r[f"flipped{k}"]) == int(len(signs) > 1)
            assert isclose(mean(batch[:k]), float(r[f"pooled{k}"]), abs_tol=1e-9, rel_tol=0)
        dates.append(dict(t=t.strftime("%Y-%m-%d %H:%M"), phase=r["phase"], anchor=a,
                          actual=float(r["actual"]), batch=batch, pooled=float(r["pooled3"]),
                          extra=float(r["pooled5"]) if n == 5 else None))
    assert len(set(d["t"] for d in dates)) == len(dates) == 53
    assert sum(d["extra"] is not None for d in dates) == 5
    dates.sort(key=lambda d: d["t"])
    assert [d["phase"] for d in dates] == ["early"]*28 + ["recent"]*25
    scores = {}
    for s in rows("scores.csv"):
        phase, method = s["phase"], s["method"]
        group = scores.setdefault(phase, {})
        assert method not in group and method in METHODS
        assert int(s["dates"]) == sum(phase in ("combined", d["phase"]) for d in dates)
        group[method] = [float(s["mape"]), int(s["hits"]) if method != "flat" else None]
    assert set(scores) == {"early", "recent", "combined"} and all(len(g) == 6 for g in scores.values())
    return dict(dates=dates, scores=scores)


def render_html():
    data = json.dumps(payload(), separators=(",", ":"), allow_nan=False)
    return PAGE.replace("__DATA__", data).encode("utf-8")


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>ETH 预测对随机种子的敏感度 · Kronos</title>
<style>
*{box-sizing:border-box}
:root{--ink:#153445;--grey:#506878;--edge:#d9e3e7;--blue:#2457a5;--wash:#edf4ff;--warm:#8a4905}
body{margin:0;background:#eff3f4;color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;padding:24px;margin:auto}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,34px);letter-spacing:-.03em}h2{font-size:18px}
.row,.switch{display:flex;align-items:center;flex-wrap:wrap;gap:8px}.row{justify-content:space-between}
header,.note,small{color:var(--grey);font-size:13px}header{margin-bottom:12px;letter-spacing:.09em;font-weight:650}
button,select{font:inherit;font-size:13px;color:inherit;background:white;border:1px solid var(--edge);padding:6px 10px;border-radius:7px;cursor:pointer}
button:focus-visible,select:focus-visible{outline:3px solid #4581d5;outline-offset:2px}
button:hover,select:hover{border-color:var(--blue)}
.switch{gap:3px;padding:3px;border-radius:9px;background:#dde7ed}
.switch button{background:transparent;border:none}.switch [aria-pressed=true]{background:white;box-shadow:0 1px 3px #1233;font-weight:bold}
#summary{display:grid;grid-template-columns:repeat(4,1fr);background:#14364a;border-radius:13px;color:white;margin:16px 0;padding:17px 0}
#summary div{padding:0 20px}#summary div+div{border-left:1px solid #496474}#summary small{color:#cee1ee}
#summary b{display:block;font-size:clamp(21px,2.2vw,27px)}#summary div:nth-child(2) b{color:#ffd5a2}
.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:16px}
section{padding:19px 20px;background:white;border:1px solid var(--edge);border-radius:13px;min-width:0}
#dates{display:grid;grid-template-columns:repeat(auto-fit,minmax(60px,1fr));gap:5px;margin:12px 0}
#dates button{color:#36556d;font-size:12px;line-height:1.35;padding:5px 0;background:#f5f8fa}
#dates .mixed{background:#fff4e2;border-color:#f4d9af;color:var(--warm)}
#dates b{display:block;font-size:14px;letter-spacing:.12em}
#dates [aria-pressed=true]{outline:2px solid var(--blue);outline-offset:-2px;background:var(--wash);color:var(--blue)}
#dates button:hover{border-color:var(--blue)}.warm{color:var(--warm);font-weight:650}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px;margin:9px 0}
td,th{border-bottom:1px solid #e6ecef;padding:6px 5px;white-space:nowrap;font-weight:normal}
th:first-child{text-align:left}thead th{font-size:12px;color:var(--grey)}
.pool{background:var(--wash);color:var(--blue)}.pool>*{font-weight:650}
.scale{width:46%;padding:0 10px}.scale i{display:block;border-radius:2px;background:#94abbc;height:11px}
.pool i{background:var(--blue)}
.readout{margin:12px 0 4px;line-height:1.9}
#market{border-top:1px solid var(--edge);padding-top:10px}
footer,main>section{margin-top:16px}.detail select{max-width:100%}
@media(max-width:970px){.grid{grid-template-columns:1fr}#dates{grid-template-columns:repeat(auto-fit,minmax(67px,1fr))}}
@media(max-width:620px){
main{padding:14px 10px}section{padding:15px 12px}#summary{grid-template-columns:repeat(2,1fr);row-gap:12px}
#summary div{padding:0 12px}#summary div:nth-child(3){border:none}
.detail{grid-row:1}#dates{grid-template-columns:repeat(auto-fit,minmax(57px,1fr))}
table{font-size:13px}td,th{padding:6px 3px}.scale{width:25%;padding:0 4px}}
@media(max-width:390px){.scale{display:none}}
</style></head><body><main>
<header class="row"><span>KRONOS　/　研究 23</span><span>ETHUSDT　·　120 小时</span></header>
<div class="row"><h1>换个随机种子，方向会变吗？</h1>
<div id="phase" class="switch" role="group" aria-label="选择研究时段">
<button data-phase="combined">全部 53 天</button><button data-phase="early">早期 28 天</button><button data-phase="recent">近期 25 天</button>
</div></div>
<p class="note">固定 1024 小时历史，每个预测日期用 Kronos-mini 采样三批，每批 64 条路径。三批合并取 192 个到期价格的均值。</p>
<div id="summary" aria-live="polite"></div>
<div class="grid">
<section>
<div class="row"><h2>逐日方向</h2><select id="subset" aria-label="筛选日期">
<option value="all">全部日期</option><option value="mixed">三批有分歧</option>
<option value="changed">合并后变向</option><option value="near">原预测接近零</option>
</select></div>
<p class="note">点日期查看预测价。每格按原批、复测一、复测二排列，<span class="warm">浅橙色</span>标出分歧。↑ 涨　↓ 跌　− 持平</p>
<div id="dates"></div><p id="count" class="note"></p>
</section>
<section class="detail">
<div class="row"><h2>单次预测</h2><select id="pick" aria-label="选择预测时间"></select></div>
<div id="detail" aria-live="polite"></div>
</section></div>
<section><div class="row"><h2>到期价格误差</h2><span class="note" id="scope"></span></div>
<table><thead><tr><th>预测方法</th><th class="scale">越短越好</th><th>MAPE</th><th>相对基线</th><th>方向正确</th></tr></thead>
<tbody id="scores"></tbody></table>
<p class="note">不变基线沿用锚点价，不判断方向。MAPE 是预测价与实际价之差的绝对值除以实际价，再按日期取平均。相对基线用百分点表示，负值表示误差更小。</p></section>
<footer class="note">这是已知结果的历史复测。重复采样只能检验方向对随机性的敏感度，53 个日期仍是 53 个观察值。批次中看涨或看跌的比例不能直接当作未来涨跌概率。</footer>
<noscript>请在本地浏览器启用 JavaScript 查看交互结果。</noscript>
</main><script>
'use strict';
const {dates,scores}=__DATA__, $=id=>document.getElementById(id);
const labels={flat:'不变基线',raw400:'原 400 小时',s0:'原批',s1:'复测一',s2:'复测二',pooled3:'三批合并'};
const sign=(x,r)=>Math.sign(x-r.anchor), arrow=x=>x>0?'↑':x<0?'↓':'−';
const marks=r=>r.batch.slice(0,3).map(x=>arrow(sign(x,r))).join('');
const mixed=r=>new Set(marks(r)).size>1, changed=r=>sign(r.batch[0],r)!==sign(r.pooled,r);
const signed=(x,n)=>(x>0?'+':'')+x.toFixed(n);
const move=(x,r)=>signed(100*(x/r.anchor-1),4)+'%';
let phase='combined', selected=dates.find(r=>r.t.startsWith('2026-01-29')), shown=[];
function overview(){
  const list=dates.filter(r=>phase==='combined'||phase===r.phase), size=list.length, group=scores[phase];
  const split=list.filter(mixed).length, ratio=x=>x+' / '+size;
  $('summary').innerHTML=[[size-split,'三批方向一致'],[split,'三批有分歧'],[list.filter(changed).length,'合并与原批方向不同'],[group.pooled3[1],'合并方向正确']]
    .map(([n,title])=>'<div><small>'+title+'</small><b>'+ratio(n)+'</b></div>').join('');
  $('scope').textContent='所选时段的 '+size+' 个日期，逐日筛选仅影响明细';
  const max=Math.max(...Object.values(group).map(v=>v[0]));
  $('scores').innerHTML=Object.entries(labels).map(([key,name])=>{
    const [mape,hits]=group[key];
    return '<tr class="'+(key==='pooled3'?'pool':'')+'"><th scope="row">'+name+'</th><td class="scale"><i style="width:'+100*mape/max+'%"></i></td><td>'+
      mape.toFixed(3)+'%</td><td>'+(key==='flat'?'—':signed(mape-group.flat[0],3))+'</td><td>'+(hits===null?'—':ratio(hits))+'</td></tr>';
  }).join('');
  for(const b of $('phase').children)b.setAttribute('aria-pressed',b.dataset.phase===phase);
  shown=list.filter(({all:()=>true,mixed,changed,near:r=>r.extra!==null})[$('subset').value]);
  $('dates').innerHTML=shown.map((r,i)=>'<button data-index="'+i+'" class="'+(mixed(r)?'mixed':'')+'" title="'+r.t+' UTC">'+
    r.t.slice(2,10)+'<b>'+marks(r)+'</b></button>').join('');
  $('pick').innerHTML=shown.map((r,i)=>'<option value="'+i+'">'+r.t+' UTC</option>').join('');
  $('pick').hidden=!shown.length;
  $('count').textContent='显示 '+shown.length+' / '+size+' 个日期，按 UTC 年、月、日排列。原批预测涨跌幅的绝对值不超过 0.30% 时额外复测两批。';
  choose(shown.includes(selected)?shown.indexOf(selected):0);
}
function choose(i){
  if(!shown.length){$('detail').textContent='此时段没有符合筛选条件的日期。';return}
  selected=shown[i];
  const r=selected;
  $('pick').value=i;
  for(const b of $('dates').children)b.setAttribute('aria-pressed',+b.dataset.index===i);
  function table(items){
    return '<table><thead><tr><th>批次</th><th>到期价</th><th>相对锚点</th></tr></thead><tbody>'+
      items.map(([name,x],j)=>'<tr class="'+(j===items.length-1?'pool':'')+'"><th scope="row">'+name+'</th><td>'+x.toFixed(4)+'</td><td>'+
        arrow(sign(x,r))+' '+move(x,r)+'</td></tr>').join('')+'</tbody></table>';
  }
  let text='<p class="readout">锚点价 <b>'+r.anchor.toFixed(2)+' USDT</b>　'+(mixed(r)?'三批有分歧':'三批一致')+'</p>';
  text+=table([['原批',r.batch[0]],['复测一',r.batch[1]],['复测二',r.batch[2]],['三批合并',r.pooled]]);
  if(r.extra!==null){
    text+='<p class="note">近零日期加测，以下两批不计入主比较。</p>';
    text+=table([['复测三',r.batch[3]],['复测四',r.batch[4]],['五批合并',r.extra]]);
  }
  $('detail').innerHTML=text+'<p id="market">120 小时后实际为 <b>'+r.actual.toFixed(2)+' USDT</b>，较锚点变动 <b>'+move(r.actual,r)+'</b>。</p>';
}
for(const b of $('phase').children)b.onclick=()=>{phase=b.dataset.phase;overview()};
$('subset').onchange=overview;
$('pick').onchange=e=>choose(+e.target.value);
$('dates').onclick=e=>{const b=e.target.closest('button');if(b)choose(+b.dataset.index)};
overview();
</script></body></html>
'''


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    output = ROOT / "docs/eth-seeds.html"
    output.write_bytes(render_html())
    print(output.name, output.stat().st_size, "bytes")
