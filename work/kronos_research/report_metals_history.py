"""Render the public, offline-readable results for studies 29–31 from verified tables."""
import csv
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
SERIES = ROOT / "outputs/kronos-series-20261227"
NAMES = ("29_metals_history", "30_metals_ratio", "31_metals_intervals")
ASSETS = {"XAUUSD":"黄金", "XAGUSD":"白银", "pooled":"金银等权"}
GROUPS = {"earlier":"新增历史", "reused":"复用日期", "all":"全部日期"}
BASE = ("flat", "raw", "calibrated")


def read(folder, name="scores.csv"):
    with (folder/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table(folder, name="scores.csv", kind="method"):
    return {(r["group"], r["symbol"], r.get(kind)):r for r in read(folder,name)}


def pct(x):
    return f"{float(x):.3f}%"


def ci(r):
    return f"{float(r['delta']):+.4f} [{float(r['ci_lo']):+.4f}, {float(r['ci_hi']):+.4f}]"


def point(folder):
    data = table(folder)
    rows = read(folder, "windows.csv")[::2]
    durations = [(datetime.fromisoformat(r["due"])-datetime.fromisoformat(r["issue"])).total_seconds()/3600
                 for r in rows]
    passed = [label for key,label in (("raw","原始均值"),("calibrated","滚动校准"))
              if all(float(data["earlier",s,key]["ci_hi"]) < 0 and float(data["earlier",s,key]["delta"]) < 0
                     for s in ("XAUUSD","XAGUSD"))]
    conclusion = ("、".join(passed)+"通过了历史检验，仍须独立前瞻验证。" if passed else
                  "原始均值和滚动校准均未达到两种金属同时改善的门槛。保留价格不变基准。")
    lines = [
        "# 29. 近 13 年黄金和白银，Kronos 能否降低终点误差？",
        "",
        "**"+conclusion+"** 主检验使用早期新增的 519 个配对日期，单列此前看过的 109 个日期。所有数字均为历史回放。",
        "",
        "[下载交互图表后在浏览器中打开](../../../docs/metals-history.html) · [分年和分段汇总](scores.csv) · [逐窗记录](windows.csv)",
        "",
        "## 主要结果",
        "",
        "每窗使用已经收盘的 400 根共同小时线，目标是第 120 根后续共同小时线的收盘价。终点 MAPE 的分母为实际到期价。差值为模型减去价格不变，单位为百分点，越低越好。方括号内为按日期配对的 95% 区间。",
        "",
        "| 样本 | 品种 | 日期数 | 价格不变 | 原始均值 | 校准后 | 原始差值及区间 | 校准差值及区间 |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for g, group in GROUPS.items():
        for s, sym in ASSETS.items():
            flat, raw, cal = [data[g,s,m] for m in BASE]
            lines.append(f"| {group} | {sym} | {raw['n']} | {pct(flat['mape'])} | {pct(raw['mape'])} | {pct(cal['mape'])} | {ci(raw)} | {ci(cal)} |")
    lines += ["", "## 方向和不确定性", "",
              "校准系数只取非负数。缩到零时，预测价格等于发出时价格，仍计入 MAPE。方向比较只统计非零预测，始终猜涨也取同一组日期。原始区间取 64 条路径的第 5 和第 95 百分位。", "",
              "| 样本 | 品种 | 原始命中 | 同期猜涨 | 校准命中 | 同期猜涨 | 零系数次数 | 系数中位数 | 原始区间覆盖率 | 区间宽度（百分点） |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g,group in GROUPS.items():
        for s, sym in list(ASSETS.items())[:2]:
            raw,cal = [data[g,s,m] for m in BASE[1:]]
            def rate(r, key):
                return f"{r[key]}/{r['calls']}" if int(r["calls"]) else "无方向"
            lines.append(f"| {group} | {sym} | {rate(raw,'hits')} | {rate(raw,'always_up')} | {rate(cal,'hits')} | {rate(cal,'always_up')} | {cal['zero_scale']} | {float(cal['median_scale']):.2f} | {float(raw['coverage']):.2%} | {float(raw['width']):.3f} |")
    lines += ["", "## 不同阶段与缺口敏感性", "",
              "按发出时间的 UTC 年份分组。早期有 199 个仅黄金有记录的小时和 18 个仅白银有记录的小时。149 个计分窗口的输入或目标期内存在单边记录，主检验统一使用两边都有的时间戳。下表首行仅保留早期没有上述差异的 370 个日期，沿用原预测与校准值。", "",
              "| 分组 | 日期数 | 黄金平盘 / 原始 / 校准 | 白银平盘 / 原始 / 校准 |",
              "| --- | ---: | --- | --- |"]
    for g in ("joint_clean","2014-2017","2018-2020","2021-2023","2024-2026"):
        summary = [" / ".join(pct(data[g,s,m]["mape"]) for m in BASE) for s in ("XAUUSD","XAGUSD")]
        name = "早期无单边差异" if g == "joint_clean" else g
        lines.append(f"| {name} | {data[g,'pooled','raw']['n']} | {summary[0]} | {summary[1]} |")
    lines += ["", "## 复现和解读", "",
              f"- 使用第 28 项存档的 76,852 个共同小时，33 根前置余量后分配 400 根上下文和 636 个目标窗口。首 8 个只校准，最后 99 根不足一窗。计分起止为 {rows[0]['issue'][:10]} 至 {rows[-1]['due'][:10]} UTC。",
              f"- 120 根共同交易小时实际经过 {min(durations):.0f} 至 {max(durations):.0f} 个自然小时，中位数 {median(durations):.0f}。仅从过去四周估计未来交易时刻，{data['all','XAUUSD','raw']['schedule_misses']} 个计分窗口的预估到期时刻与实际不同。最终标签按事后共同交易日历计算。",
              "- 固定 Kronos-mini 权重，MX250 上每个品种每窗采样 64 次。前 527 对由本次生成，后 109 对精确复用第 28 项的 8 对预热、98 对主实验和 3 对 12 月预测，按更长的历史重新拟合校准系数。原始输入取双边报价字段均值，成交量和成交额置零。",
              "- 每个品种独立使用发出时已到期的全部窗口，从 0 到 1 按 0.05 步长选择使过去 MAPE 最低的系数，同分选较小值。两品种等权先取同日误差平均。按连续 4 个日期为一组循环重采样 10,000 次，不在重采样中重训模型。只有同一方法在两种金属上均降低误差且各自区间上限均小于零才通过。",
              "- 训练语料可能与早期历史重叠，未调整多个方法和多个分组之间的比较。结果不代表未来表现，未验证交易成本或收益。原始数据留在本地。公开存档支持对预测终点和已保存的实现收益复算，原始报价仍需单独取得。",
              "", "[固定协议](protocol.json) · [终点采样](endpoints.json) · [金银比](../30_metals_ratio/report.md) · [区间校准](../31_metals_intervals/report.md)"]
    return "\n".join(lines)+"\n"

def relative(folder):
    data = table(folder)
    contrasts = table(folder,"comparisons.csv","baseline")
    ctrl = table(folder,"timing.csv","unused")
    ok = all(float(contrasts["earlier","pooled",k]["ci_hi"]) < 0 and
             float(contrasts["earlier","pooled",k]["delta"]) < 0 for k in ("flat","own"))
    note = ("加入金银比通过预定的两项历史比较，尚需独立前瞻验证。" if ok else
            "加入金银比没有通过预定的双重检验，现有证据不足以采用这组特征。")
    lines = ["# 30. 金银比能否降低 120 根共同小时线的预测误差？", "",
             "**"+note+"** 早期新增 407 个日期是主检验。下表为终点价格 MAPE，越低越好。", "",
             "| 样本 | 品种 | 日期数 | 平盘 | 延续上期收益 | 原始均值 | 只看本品种 | 加入金银比 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g,group in GROUPS.items():
        for s,sym in ASSETS.items():
            values = " | ".join(pct(data[g,s,m]["mape"]) for m in ("flat","momentum","raw","own","ratio"))
            lines.append(f"| {group} | {sym} | {data[g,s,'flat']['n']} | {values} |")
    lines += ["", "## 主检验", "",
              "用含金银比的回归误差减去各对照误差，负数代表改善。每个交易日期先对两种金属等权平均。两项差值的均值和 97.5% 双侧区间上限都必须小于零。按日期配对、每 4 期一组循环重采样 10,000 次，使用 Bonferroni 校正。单位为百分点。", "",
              "| 品种 | 相对本品种模型 | 相对平盘 | 方向命中 | 同期始终猜涨 |",
              "| --- | --- | --- | ---: | ---: |"]
    for s,sym in ASSETS.items():
        d = data["earlier",s,"ratio"]
        hit = f"{d['hits']}/{d['calls']}" if d["calls"] else "—"
        up = f"{d['always_up']}/{d['calls']}" if d["calls"] else "—"
        lines.append(f"| {sym} | {ci(contrasts['earlier',s,'own'])} | {ci(contrasts['earlier',s,'flat'])} | {hit} | {up} |")
    timing = ctrl["earlier","pooled",None]
    lines += ["", f"固定预测值并同步打乱金银的预测日期 1,000 次，平均误差 {pct(timing['shuffle_mean'])}，其中 {timing['shuffle_le']} 次不高于原顺序。这个对照仅用于检查时间对应关系，未重新训练，不作为独立的显著性检验。", "",
              "## 比较方法", "",
              "- 前 20 期形成历史特征，随后 100 期为初始拟合。对每个品种单独拟合带截距的岭回归，在下一次预测时只纳入已到期收益。每次拟合用训练期均值和总体标准差做标准化。斜率惩罚为训练行数的 0.1 倍，截距不惩罚。",
              "- 本品种输入为 Kronos 原始均值、过去 1 期和 3 期对数收益，以及过去 20 期的对数收益标准差。加入金银比的模型另取金减银的 1 期和 3 期对数收益差，以及当前对数金银比相对最近 20 个发出时点的标准分数。每期为 120 根共同交易小时线。",
              "- 本项与第 31 项共享 407 个早期日期和 109 个复用日期。第 29 项只需 8 期预热，样本数不同，表内给出相同日期上的全部对照。历史预测可能与预训练期重叠，未模拟交易。", "",
              "[固定协议](protocol.json) · [逐窗输入和结果](windows.csv) · [汇总](scores.csv) · [配对差值](comparisons.csv) · [打乱对照](timing.csv) · [第 29 项](../29_metals_history/report.md)"]
    return "\n".join(lines)+"\n"


def bands(folder):
    data = table(folder)
    delta = table(folder,"comparisons.csv","unused")
    primary = delta["earlier","pooled",None]
    coverage_ok = all(.87 <= float(data["earlier",s,"kronos_cal"]["coverage"]) <= .93 for s in ("XAUUSD","XAGUSD"))
    win = float(primary["ci_hi"]) < 0 and float(primary["delta"]) < 0
    note = ("校准后的 Kronos 区间通过了预定的历史筛选，仍需独立前瞻检验。" if win and coverage_ok else
            "校准后的 Kronos 区间未通过预定的双重筛选，尚不能据此采用。")
    lines = ["# 31. 校准后的金银 90% 区间是否比平盘区间更有用？", "",
             "**"+note+"** 主检验使用 407 个新增配对日期，同时考虑真实覆盖率和区间宽度。", "",
             f"- 黄金和白银各自的校准覆盖率须在 87% 至 93% 内。这项要求{'已满足' if coverage_ok else '未满足'}。",
             f"- 校准 Kronos 减去同样校准的平盘区间，金银等权 Winkler 分数差值及 95% 区间为 **{ci(primary)}**。区间上限须小于零，这项要求{'已满足' if win else '未满足'}。",
             "", "## 新增历史的区间质量", "",
             "| 品种 | 方法 | 覆盖率 | 平均宽度（百分点） | 跌破下界 | 突破上界 | Winkler 分数 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    labels = {"raw":"原始分位数","volatility":"历史波动率","flat_cal":"滚动校准平盘","kronos_cal":"滚动校准 Kronos"}
    for s,sym in list(ASSETS.items())[:2]:
        for m,label in labels.items():
            r = data["earlier",s,m]
            lines.append(f"| {sym} | {label} | {float(r['coverage']):.2%} | {float(r['width']):.3f} | {r['below']} | {r['above']} | {float(r['winkler']):.3f} |")
    lines += ["","## 同期配对比较", "",
              "下表每个日期先平均金银两种分数，再按日期平均。差值为滚动校准的 Kronos 减去滚动校准的平盘，越低越好。", "",
              "| 样本 | 日期数 | 原始 | 历史波动率 | 校准平盘 | 校准 Kronos | 差值及 95% 区间 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for g,group in GROUPS.items():
        values = " | ".join(f"{float(data[g,'pooled',m]['winkler']):.3f}" for m in labels)
        r = delta[g,"pooled",None]
        lines.append(f"| {group} | {r['n']} | {values} | {ci(r)} |")
    lines += ["","## 校准方法", "",
              "- 原始区间为 64 条路径的 5% 和 95% 分位数。历史波动率区间以零收益为中心，两侧各取过去 20 期已实现收益总体标准差的 1.645 倍。",
              "- 每次用实际值超出原区间的距离除以当时过去 20 期的标准差。落在区间内时距离为零。在最近 100 期已到期记录中取第 91 小的分数，乘以当前标准差，向两侧扩宽。平盘对照从零宽度开始，独立应用相同方法。",
              "- Winkler 分数等于区间宽度加超界距离的 20 倍，以收益百分点计。既惩罚过宽的区间，也惩罚漏掉大幅行情。差值区间采用四期循环区组重采样 10,000 次。时间序列存在依赖和波动变化，此做法不保证未来达到 90% 覆盖率。", "",
              "[固定协议](protocol.json) · [逐窗区间](windows.csv) · [汇总](scores.csv) · [配对差值](comparisons.csv) · [第 29 项](../29_metals_history/report.md)"]
    return "\n".join(lines)+"\n"


def reports(series):
    return {name: render(series/name).encode("utf-8")
            for name, render in zip(NAMES, (point,relative,bands),strict=True)}


if __name__ == "__main__":
    for name, content in reports(SERIES).items():
        (SERIES/name/"report.md").write_bytes(content)
    from plot_metals_history import render_html
    (ROOT/"docs/metals-history.html").write_bytes(render_html(SERIES/NAMES[0]))
