"""A self-contained, deterministic study 28 report. No model or network needed."""
import csv
from datetime import datetime, timedelta
from html import escape
import json
from math import isfinite


NAMES = {"XAUUSD": "现货黄金", "XAGUSD": "现货白银"}
METHODS = {"flat": "价格不变", "raw": "原始预测", "calibrated": "滚动校准"}


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            for key in r.keys() - {"symbol", "method", "issue", "due"}:
                if r[key] == "":
                    r[key] = None
                else:
                    r[key] = float(r[key])
                    if not isfinite(r[key]):
                        raise ValueError((path, key))
            yield r


def _time(value):
    dt = datetime.fromisoformat(value)
    if dt.utcoffset() != timedelta(0):
        raise ValueError("Expected UTC close time")
    return dt.isoformat(" ", timespec="minutes")[:16]


def _score(key, row):
    flat = key == "flat"
    delta = "基准" if flat else f"{row['delta']:+.3f}"
    ci = "—" if flat else f"[{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}]"
    wins = "—" if flat else f"{int(row['wins'])} / {int(row['n'])}"
    direction = "无方向" if not row["calls"] else f"{int(row['hits'])} / {int(row['calls'])}"
    return (f'<tr><th scope="row">{METHODS[key]}</th><td><b>{row["mape"]:.3f}%</b></td>'
            f'<td>{delta}</td><td>{ci}</td><td>{wins}</td><td>{direction}</td></tr>')


def _panel(symbol, scores, windows):
    raw, cal = scores["raw"], scores["calibrated"]
    summary = "".join(_score(k, scores[k]) for k in METHODS)
    n = len(windows)
    body = []
    for i, w in enumerate(windows, 1):
        cells = [str(i), w["issue"], w["due"]]
        cells.extend(f"{w[k]:+.2%}" for k in ("realized", "raw", "calibrated"))
        cells.append(f"{w['scale']:.2f}")
        cells.extend(f"{w[k + '_error']:.3f}%" for k in METHODS)
        cells.extend(f"{w[k]:+.2%}" for k in ("q05", "q95"))
        cells.append(f"{abs(w['schedule_error_hours']):g}")
        body.append("<tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    return f"""
    <section id="{symbol}">
      <h2>{NAMES[symbol]} <small>{symbol[:3]}/USD</small></h2>
      <div class="scroll"><table>
      <thead><tr><th>方法</th><th>终点 MAPE</th><th>较基准差值</th><th>差值的 95% 置信区间</th>
      <th>误差更小 / 总数</th><th>方向命中 / 出手</th></tr></thead>
      <tbody>{summary}</tbody></table></div>
      <div class="facts">
        <div>始终猜涨命中<b>{int(raw['always_up'])} / {n}</b></div>
        <div>校准系数为零<b>{int(cal['zero_scale'])} / {n}</b></div>
        <div>原始 90% 区间覆盖率<b>{raw['coverage']:.1%}</b></div>
        <div>原始区间平均宽度<b>{raw['width']:.2f} 个百分点</b></div>
      </div>
      <div class="interactive" hidden>
        <h3>逐窗误差</h3>
        <p>每个点代表一次预测。线越低，终点价格误差越小。点击图表或移动滑块可对照下方明细。</p>
        <div class="legend"><span>价格不变</span><span>原始预测</span><span>滚动校准</span></div>
        <svg role="img" aria-label="{NAMES[symbol]}三种方法逐窗终点价格绝对百分比误差"></svg>
        <div class="axis"><span>{windows[0]['issue'][:10]}</span><span>按发出时间排列</span>
        <span>{windows[-1]['issue'][:10]}</span></div>
        <input type="range" aria-label="{NAMES[symbol]}选择窗口" min="1" max="{n}" value="{n}">
        <output aria-live="polite"></output>
      </div>
      <details><summary>查看全部 {n} 个窗口</summary>
      <div class="scroll full"><table><thead><tr>
        <th>序号</th><th>发出 UTC</th><th>到期 UTC</th><th>实际涨跌</th><th>原始预测</th>
        <th>校准预测</th><th>系数</th><th>基准误差</th><th>原始误差</th><th>校准误差</th>
        <th>原始 5% 分位</th><th>原始 95% 分位</th><th>日历绝对偏差（小时）</th>
      </tr></thead><tbody>{''.join(body)}</tbody></table></div></details>
    </section>"""


def render_html(folder):
    """Return an offline UTF-8 report for the archived 28_metals directory."""
    p = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    n = p["windows"]
    scores = {s: {} for s in NAMES}
    windows = {s: [] for s in NAMES}
    for r in _read(folder / "scores.csv"):
        by_method = scores[r["symbol"]]
        if r["method"] in by_method or r["n"] != n:
            raise ValueError("Duplicate score or unexpected window count")
        by_method[r["method"]] = r
    for r in _read(folder / "windows.csv"):
        r["issue"], r["due"] = _time(r["issue"]), _time(r["due"])
        windows[r["symbol"]].append(r)
    panel = []
    dates = None
    for symbol, records in windows.items():
        records.sort(key=lambda row: row["issue"])
        pairs = [(r["issue"], r["due"]) for r in records]
        if (scores[symbol].keys() != METHODS.keys() or len(records) != n
                or len({i for i, _ in pairs}) != n or any(i >= d for i, d in pairs)
                or (dates is not None and dates != pairs)):
            raise ValueError("Expected matched metal forecast windows")
        dates = pairs
        panel.append(_panel(symbol, scores[symbol], records))
    data = json.dumps(windows, ensure_ascii=True, separators=(",", ":"), sort_keys=True).replace("<", r"\u003c")
    description = escape(f"{p['model']} · 回看 {p['lookback']} 根 · 每窗 {p['count']} 条采样路径")
    return (_HEAD + f"""
    <header><div class="kicker">KRONOS RESEARCH　 /　 28</div>
    <h1>黄金与白银的预测误差</h1>
    <p>{description}</p>
    <p>{dates[0][0][:10]} 至 {dates[-1][1][:10]} UTC　·　每种金属 {n} 个配对窗口</p></header>
    <main><p>每次预测后续第 {p['horizon']} 根有效小时线的收盘价。休市期间不补线，实际经过的自然小时数会更长。
    涨跌幅相对发出时的价格计算，价格误差以到期实际价格为分母。</p>
    <p>差值和置信区间以百分点计。负值表示平均误差低于价格不变基准。区间含零时，这组数据仍无法区分两种方法的平均误差。
    零涨跌预测不计入方向出手次数。</p>
    <nav aria-label="跳至品种"><a href="#XAUUSD">黄金 ↓</a><a href="#XAGUSD">白银 ↓</a></nav>
{''.join(panel)}
    <aside><h3>复核说明</h3>
    <p>每个品种先用 {p['warmup_windows']} 个更早的窗口预热。校准系数只用发出预测时已经到期的记录估计。
    系数为零时，校准价格与价格不变基准重合。原始预测区间取采样的第 5 和第 95 百分位。</p>
    <p>置信区间按连续 4 个窗口为一组，进行 10,000 次循环区组重采样。日历绝对偏差衡量预计和实际到期时刻相差的小时数。</p>
    <p>使用 Dukascopy 买卖报价各字段的中点近似值。数据快照为 xarg-data <code>{escape(p['commit'][:12])}</code>。
    这是历史回测，尚未验证未来表现，表中未计算交易盈亏。</p>
    </aside></main>""" + '<script type="application/json" id="archive">' + data + '</script>' + _JS).encode("utf-8")


_HEAD = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>黄金与白银的预测误差 · Kronos 28</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#132e3c;background:#f4f6f5;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#122f3e;color:white;padding:44px max(5%,calc(50% - 530px))}
header p{color:#dce7eb;margin:4px 0}.kicker{letter-spacing:3px;color:#f1c881;font-size:13px}
h1{font-size:clamp(27px,5vw,42px);margin:10px 0}h2,h3{margin:0 0 10px}small{font-size:15px;color:#586e79}
main{width:min(1100px,94%);margin:26px auto 60px}p{color:#415969;margin:9px 0}
nav a{color:#00695f;margin-right:25px}section{background:white;padding:clamp(14px,3vw,30px);margin:22px 0;border:1px solid #dce5e6;border-radius:14px}
.scroll{overflow:auto}.full{max-height:420px}table{border-collapse:collapse;white-space:nowrap;font-size:14px;width:100%}
td,th{text-align:right;border-bottom:1px solid #e4eaed;padding:10px 12px}tr>:first-child{text-align:left}
thead th{background:#eff3f6;position:sticky;top:0;color:#435769}tbody tr:hover{background:#f5faf9}
.facts{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;background:#f3f8f7;padding:16px;margin:20px 0;border-radius:8px;font-size:13px;color:#415969}
.facts b{display:block;font-size:18px;color:#143c44}.interactive p,aside p{font-size:14px}
.legend,.axis{display:flex;gap:16px;font-size:13px;flex-wrap:wrap}.axis{justify-content:space-between;color:#566875;font-size:12px}
.legend span:before{content:"";display:inline-block;width:18px;margin:0 6px 3px 0;border-top:3px solid #60697b}
.legend span:nth-child(2):before{border-color:#bf611a}.legend span:nth-child(3):before{border-color:#007b70}
svg{width:100%;height:250px;display:block;cursor:crosshair}input{width:100%;accent-color:#007b70;margin:14px 0}
output{display:block;background:#f5f7fa;padding:14px;border-radius:8px;font-size:14px;white-space:pre-line}
summary{color:#00695f;cursor:pointer;margin-top:16px}aside{padding:12px}code{font-size:14px}
@media(max-width:720px){.facts{grid-template-columns:1fr 1fr}.facts b{font-size:16px}.legend{gap:9px}body{font-size:15px}}
@media print{header{background:white;color:#132e3c}header p,.kicker{color:#415969}nav,input,details{display:none}section{break-inside:avoid}table{font-size:11px}td,th{padding:5px}}
</style><body>"""


_JS = """
<script>
const archive = JSON.parse(document.getElementById('archive').textContent);
for (const [symbol,rows] of Object.entries(archive)) {
  const view = document.getElementById(symbol).querySelector('.interactive');
  const svg = view.querySelector('svg'), slider = view.querySelector('input'), out = view.querySelector('output');
  view.hidden = false;
  const keys = ['flat_error','raw_error','calibrated_error'];
  const colors = ['#60697b','#bf611a','#007b70'];
  const top = Math.max(1,Math.ceil(Math.max(...rows.flatMap(r=>keys.map(k=>r[k])))));
  const y = v => 234 - 212*v/top;
  const pct = v => (100*v).toFixed(2)+'%';
  function draw() {
    const w = svg.clientWidth, x = i => 48+(w-56)*i/Math.max(1,rows.length-1);
    const i = Number(slider.value)-1, r = rows[i];
    const lines = [];
    for (let j=0; j<=4; j++) {
      const tick = top*j/4, h = y(tick);
      lines.push('<path stroke="#dee6e9" d="M48 '+h+' H'+(w-8)+'"/>',
        '<text x="42" y="'+(h+4)+'" text-anchor="end" font-size="11" fill="#566875">'+tick+'%</text>');
    }
    keys.forEach((k,j)=>{
      const points = rows.map((row,index)=>x(index)+','+y(row[k])).join(' ');
      lines.push('<polyline fill="none" stroke="'+colors[j]+'" stroke-width="1.8" points="'+points+'"/>');
    });
    lines.push('<path stroke="#475465" stroke-dasharray="3 3" d="M'+x(i)+' 12 V234"/>');
    keys.forEach((k,j)=>lines.push('<circle cx="'+x(i)+'" cy="'+y(r[k])+'" r="4" stroke="white" fill="'+colors[j]+'"/>'));
    svg.innerHTML = lines.join('');
    out.textContent = [
      '第 '+(i+1)+' 窗　'+r.issue+' → '+r.due+' UTC',
      '实际涨跌 '+pct(r.realized)+'　原始预测 '+pct(r.raw)+'　校准预测 '+pct(r.calibrated)+'　系数 '+r.scale.toFixed(2),
      '价格误差　基准 '+r.flat_error.toFixed(3)+'%　原始 '+r.raw_error.toFixed(3)+'%　校准 '+r.calibrated_error.toFixed(3)+'%',
      '原始区间 '+pct(r.q05)+' 至 '+pct(r.q95)+'　'+(r.q05<=r.realized && r.realized<=r.q95 ? '覆盖实际涨跌' : '未覆盖实际涨跌')
    ].join('\\n');
  }
  slider.addEventListener('input', draw);
  svg.addEventListener('click', e=>{
    slider.value = 1+Math.round((e.clientX-svg.getBoundingClientRect().left-48)*(rows.length-1)/(svg.clientWidth-56));
    draw();
  });
  window.addEventListener('resize',draw);
  draw();
}
</script></body></html>
"""
