"""Build the desktop research note from the checked figures and repository notes."""
from pathlib import Path
from collections import Counter
import re
import csv
import pandas as pd
import numpy as np
from github_study_data import HERE, OUT, OLD, ASSETS, DATES, plan, load, write, sha

SUB=OUT/"supplement_chronos2"
TITLE="Kronos_GitHub项目与回测补充.md"
NAMES={"flat":"价格不变","kronos_raw":"Kronos 原始","kronos_calibrated":"Kronos 校准","lightgbm":"LightGBM",
       "chronos_bolt":"Chronos-Bolt-Tiny","chronos2":"Chronos-2 Small¹","buy_hold":"买入持有","cash":"空仓","momentum":"五日动量"}
MODELS=["flat","kronos_calibrated","kronos_raw","lightgbm","chronos_bolt","chronos2"]
STRATS=["cash","buy_hold","momentum",*MODELS[1:]]


def link(name,path):
    assert path.exists(),path
    return f"[{name}]({path.resolve().as_uri()})"


def pct(x,dec=2,signed=False):
    return f"{x:+.{dec}f}%" if signed and x!=0 else f"{x:.{dec}f}%"


def main():
    for path in [OUT/"study_audit.json",OUT/"verification.json",SUB/"verification.json"]:
        info=load(path)
        for key,h in info['files'].items():assert sha(path.parent/key)==h
    docs={r['project']:r for r in load(OUT/'github_sources.json')}
    items=load(HERE/'github_project_notes.json')
    assert len(docs)==len(items)==30 and set(docs)=={row[1] for row in items}
    assert all(re.fullmatch('[0-9a-f]{40}',i['readme_blob']) for i in docs.values())
    stars={x['full_name'] for x in load(HERE.parents[1]/'outputs/github-northfish0311-stars.json')}
    assert set(docs)&stars=={'ccxt/ccxt','mementum/backtrader'}
    allmetrics=pd.concat([pd.read_csv(o/"forecast_metrics.csv") for o in [OUT,SUB]])
    allperf=pd.concat([pd.read_csv(o/"replay.csv") for o in [OUT,SUB]])
    met=allmetrics.set_index(['split','asset','model'])
    perf=allperf.set_index(['split','delay_h','asset','method'])
    assert met.index.is_unique and perf.index.is_unique
    old=pd.read_csv(OUT/'legacy_comparison.csv')
    prior=pd.read_csv(OUT/'saved_forecasts.csv')
    timing=pd.read_csv(OUT/'timing_diagnostic.csv').set_index("model")
    xau=load(OUT/'xau/quality.json')
    checks=load(OUT/'backtrader_verification.json')
    both=load(SUB/'verification.json')
    assert checks["previous_orders_matched"]==58 and checks["passed"] and both["passed"]
    seg=met.loc['later','ALL','kronos_calibrated']
    assert len(prior)==8 and not prior.hit.any() and (prior.forecast_return_pct>0).all() and (prior.actual_return_pct<0).all()
    log=[]
    def paragraph(s):log.extend([s,''])
    def table(headers, rows, numeric=True):
        log.append('| '+' | '.join(headers)+' |')
        log.append('| '+' | '.join(['---']+(['---:'] if numeric else ['---'])*(len(headers)-1))+' |')
        for r in rows:
            assert len(r)==len(headers)
            log.append('| '+' | '.join(map(str,r))+' |')
        log.append('')
    paragraph('# Kronos 交易研究补充 · GitHub 项目与实测')
    paragraph('2026 年 12 月 25 日整理　·　币安 BTC/USDT、ETH/USDT 现货　·　历史回放截至 12 月 22 日　·　所有时间均为 UTC')
    paragraph('**结论**　这次没有找到值得替换 Kronos 的模型。校准版在新增 35 天的五日终点误差为 **4.996%**，价格不变为 **5.053%**，差距仅 0.057 个百分点。拆开看，BTC 略有改善，ETH 仍落后。没有足够证据据此开仓。')
    paragraph('**如果只看三个项目**　想研究预测有没有增量信息，先看 [Kronos 独立评估](https://github.com/Lavonideeer/kronos-preregistered-evaluation)。想判断少亏是否源于减少持仓，读 [Kronos 策略验证](https://github.com/TronJuan/kronos-strategy-research)。想搭建自己的研究界面，可看 [MarketForge AI](https://github.com/bryanssss/marketforge-ai)。后文列出 30 个项目及本次实际使用范围。')
    paragraph('**项目怎么选**　想找现成的数字货币策略，可从 [Freqtrade 示例库](https://github.com/freqtrade/freqtrade-strategies) 挑一条规则，先按官方的[前视偏差检查](https://www.freqtrade.io/en/stable/lookahead-analysis/)核对，再做模拟。想拿黄金的原始报价，可直接看[双边分钟数据](https://github.com/kevingtlin/Market-Data-Lab)。这两类项目分别解决策略实现和数据问题。')
    paragraph('## 一、四批已存档预测的到期结果')
    paragraph('依据本地已有的四批冻结文件，把 120 小时预测价逐个对齐到后来收盘的真实价格。表中为校准版相对锚点的涨跌幅，预测与实际各用同一锚点。')
    rows=[]
    for when,g in prior.groupby("issued_at"):
        g=g.set_index("asset")
        rows.append([pd.Timestamp(when).strftime('%m-%d %H:%M')]+[pct(g.loc[a,k],2,True) for a in ASSETS for k in ['forecast_return_pct','actual_return_pct']])
    table(['预测起点','BTC 预测','BTC 实际','ETH 预测','ETH 实际'],rows)
    paragraph(f'四批共 8 条都预测上涨，到期全部下跌。11 月 6 日两批仅差一小时，部分预测期也彼此重叠，不能按 8 次独立试验解释。逐条平均终点误差为 {pct(prior.forecast_close_endpoint.mean())}，价格不变为 {pct(prior.flat_baseline_endpoint.mean())}。'+link('原始预测与实际价对照',OUT/'saved_forecasts.csv')+'。')
    paragraph('## 二、同样的时间窗口，换模型有用吗')
    paragraph('冻结的两年数据每个资产各有 17,520 根小时线。本次另取随后 1,200 根已收盘小时线。旧段为 8 月 4 日 12 时至 11 月 2 日 12 时，18 个五日窗口。新增段为 11 月 17 日 12 时至 12 月 22 日 12 时，7 个五日窗口。中间 15 天与前节存档的预测期有重叠，单列核对。两段均为历史回放，分别统计。')
    paragraph('**主指标为第 120 小时收盘价的平均绝对百分比误差**，用预测价与实际价之差的绝对值除以实际价，再对币种和日期等权平均。24 小时列只评估第 24 小时。路径误差衡量整个 120 小时中每个收盘价的平均误差，三者应分别比较。')
    rows=[]
    for m in MODELS:
        a,b=met.loc['old','ALL',m],met.loc["later","ALL",m]
        rows.append([NAMES[m],pct(a.ape120,3),pct(b.ape120,3),pct(b.ape24,3),pct(b.path_mape,3) if pd.notna(b.path_mape) else '无逐时路径',f"{int(b.hit120)}/14" if m!="flat" else '不判方向'])
    table(['方法','旧段 120h','新增 120h','新增 24h','新增路径误差','新增 120h 方向'],rows)
    paragraph(f'校准版相对价格不变的终点误差差值为 {seg.delta120:+.3f} 个百分点。按日期成对重采样 10,000 次，同一天的两个币一起抽取，描述性 95% 区间为 [{seg.ci_low:+.3f}, {seg.ci_high:+.3f}] 个百分点。区间跨过零，且只有 7 个日期。相邻窗口也可能相关。')
    paragraph('新增 14 个资产窗口中有 10 个下跌，始终猜跌会命中 10 次。校准版命中 9 次。这个事后对照反映该时段跌势集中，不能外推成下一期方向。')
    rows=[]
    for a in ASSETS:
        rows.append([a[:3]]+[pct(met.loc["later",a,m].ape120,3) for m in MODELS])
    table(['币种','价格不变','校准版','原始版','LightGBM','Bolt-Tiny','Chronos-2¹'],rows)
    paragraph('**ETH 的例子**　12 月 2 日开始的五天，校准版预测约 −0.42%，实际约 −12.04%。方向正确仍可能严重低估幅度。整段 ETH 的校准误差高于不变基线，不能把 BTC 的改善套到 ETH 上。')
    paragraph('本轮先固定主要实验规则，再下载新增行情。Kronos-mini 使用 400 根 H1、64 次采样、原始均值和已冻结的五段收缩系数 0.50、0.85、0.75、0.80、0.50。新窗口用本机 MX250 的 CUDA 推理并检查缓存计算与完整前向的一致性。新增生成样本中有 5,179 / 107,520 根的高低价关系异常，只使用预测收盘价，成交与估值都取真实行情。')
    paragraph('LightGBM 用两种资产的历史特征合并训练，每种资产 1,237 条样本，最后一个训练标签在 8 月 4 日 04 时已知。分别预测 24 和 120 小时收益。两个 Chronos 版本只看 400 根历史收盘价，取预测中位数。各模型输入信息不同，比较的是整套配置。')
    paragraph('¹ [Chronos-Bolt-Tiny](https://huggingface.co/amazon/chronos-bolt-tiny) 原生预测 64 步，120 小时结果依赖库的续推。[Chronos-2 Small](https://huggingface.co/autogluon/chronos-2-small) 是查看首轮结果后追加的探索性对照，单窗口独立推理，关闭跨序列学习，可直接预测 120 步。预训练模型是否接触过相近行情无法完全排除。')
    paragraph('## 三、同一套规则下的模拟交易')
    paragraph('两币各占初始资金的一半，独立复利。每 120 小时检查一次信号，预期涨幅超过 0.50% 才持有，否则保留现金。动量用前 120 小时涨幅。持仓不变时不换手。按下一根开盘价成交，每边计 0.10% 手续费和 0.05% 滑点，最后收盘统一平仓。费用是模拟假设。下表为各段累计净收益，不年化。')
    rows=[]
    for s in STRATS:
        a=perf.loc["old",0,"ALL",s]; b=perf.loc["later",0,"ALL",s]; lag=perf.loc["later",1,"ALL",s]
        rows.append([NAMES[s],pct(a.net_pct,2,True),pct(b.net_pct,2,True),pct(b.drawdown_pct),pct(b.exposure_time_pct,1),int(b.orders),pct(lag.net_pct,2,True)])
    table(['策略','旧 90 天','新增 35 天','新增最大回撤','新增持仓时间','新增订单','延迟 1h 后净收益'],rows)
    paragraph('持仓时间是两个子账户有仓位的小时比例均值。延迟一小时的测试只把调仓推迟到第二根开盘。Backtrader 以预先固定的信号决定方向，按当根开盘价计算可买数量，固定滑点允许成交价落在当根高低价之外。没有模拟盘口、最小订单、资金容量和部分成交。')
    t=timing.loc['kronos_calibrated']
    paragraph(f'**少亏能否说明会择时**　校准版在新增段只有 4 笔订单，BTC 持有 1 个窗口，ETH 持有 2 个。保持两币联合持仓状态的次数和各自买卖次数不变，把状态重新排列，有 {int(t.n_schedules)} 种可能。收益中位数为 {pct(t.median_pct)}，其中 {int(t.better)} 种优于模型，最好的也只有 {pct(t.max_pct)}。低持仓本身就能减少这段下跌中的损失。这是事后诊断，不能证明择时能力。')
    paragraph('**原报告的两个口径修正**　旧区间原始 Kronos 组合为 +4.09%，高于空仓的 0%，低于买入持有的 +21.61%。其中 BTC 为 +21.46%，ETH 为 −13.28%。原附录末尾关于组合跑输空仓的说法需要修正。另外，本机 AKShare 的 stock_zh_a_hist 接口把 `qfq` 定义为前复权，`hfq` 为后复权。A 股结果本轮未重跑。')
    paragraph('### 同窗口复核 mini、small、base')
    paragraph('原附录的 18 窗口实验标注 base 未跑完。下面单独使用本项目已有的 8 路采样缓存，按文件摘要和种子核对后重新计算。只含旧段 BTC、ETH 各 18 窗，原始输出 s=1。与附录的另一组实验分开保留。')
    rows=[]
    for m in ['mini','small','base']:
        g=old[old.model==m]
        rows.append([m,len(g),pct(g.path_mape.mean(),4),pct(g.endpoint.mean(),4)])
    table(['版本','窗口','路径误差','终点误差'],[['价格不变',36,pct(old.flat.mean(),4),pct(met.loc['old','ALL','flat'].ape120,4)],*rows])
    paragraph('三种原始输出有明显差别。s=0 会把所有预测变为锚点价，因此只能用来计算不变基线。这里的采样数为 8，上面的策略主表为 64。')
    paragraph('## 四、黄金数据进展')
    paragraph('Dukascopy 直连接口返回 HTTP 429。本次使用 [Market-Data-Lab 的固定版本](https://github.com/kevingtlin/Market-Data-Lab/blob/9d19afba6e1a1c2f9c4fbe85cb2fcf2778584dc7/XAUUSD_DUKASCOPY_M1_BID_ASK_README.md)，由维护者标注为 Dukascopy 的 XAU/USD 现货买卖报价。已核对 2024 年 10 月至 2026 年 9 月的 48 个月度文件和两份审计清单，尚未与第二家报价源逐笔对照。')
    paragraph(f'已配对 {xau["matched"]:,} 条分钟买卖报价。2026 年 8 月 16 日 23:59 只有卖方报价，聚合时已排除。共 {xau["hours_with_rows"]:,} 个小时有记录，其中 {xau["both_sides_constant_hours"]:,} 个小时买卖双方的报价各自保持不变，{xau["hours_with_fewer_than_60_pairs"]} 个小时不足 60 对报价。各月对休市时段的保留方式存在变化，原文件也缺少真实成交量和成交额。小时表保留质量标记，不补造价格或成交额。黄金未参与本轮币种收益比较，没有生成 XAU/USD 交易信号。')
    paragraph(link('XAU/USD 小时表',OUT/'xau/xauusd_h1_review.csv')+' · '+link('数据质量检查',OUT/'xau/quality.json')+' · '+link('月度清单核对',OUT/'xau/audit.csv'))
    paragraph('## 五、GitHub 项目索引')
    paragraph('核对了 30 个公开仓库，其中 28 个未出现在上次保存的 48 项公开加星清单里。Backtrader 与 CCXT 已在原清单。下表按本机实测、数据核验、方法参考和文档阅读分别标注。仓库自述与本机回测分开记录。')
    catalog=[]
    for cat in dict.fromkeys(row[0] for row in items):
        paragraph('### '+cat)
        group=[]
        for section,repo,purpose,note,scope in items:
            if section!=cat:continue
            source=docs[repo]
            url="https://github.com/"+repo
            group.append([f"[{repo}]({url})",purpose,scope,note])
            catalog.append(dict(category=cat,project=repo,url=url,purpose=purpose,status=scope,
                                remarks=note,prior_star=repo in stars,readme=source["url"],blob=source["readme_blob"]))
        table(['仓库','用途','核查范围','用于当前研究时的要点'],group,False)
    pd.DataFrame(catalog).to_csv(OUT/"project_index.csv",encoding="utf-8-sig",index=False)
    paragraph('## 六、验证与复现')
    archive=load(OUT/'binance_archives/crosscheck.json')
    assert archive['verified'] and archive['n_hours']==1560 and all(x['max_close_difference']==0 for x in archive['files'])
    paragraph('用[币安公开归档](https://github.com/binance/binance-public-data)的 11 月整月包及 12 月 2 日、7 日、22 日日包，与接口数据逐行核对。两币合计 1,560 根重叠小时线的开高低收、成交量和成交额一致，8 个压缩包均通过官方摘要核验。两种获取方式属于同一交易所。'+link('归档核对记录',OUT/'binance_archives/crosscheck.json')+'。')
    paragraph('先核对冻结数据与历史预测缓存，再对比同一批起点。主实验按 7 种策略、2 个资产、2 个时段和 2 种延迟跑了 56 次 Backtrader 资产回放，追加模型另跑 8 次。原报告 58 笔订单的方向、时间、数量、费用与价格均通过核对。全部组合净值用另一套逐段持仓算法复算，最大归一化净值差低于 5 × 10⁻¹³。计算一致只能说明规则实现相符。')
    paragraph('数据源为[币安现货 K 线接口](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints)，不涉及私有账户。使用本机原有 Python 环境和项目内隔离的 Backtrader 1.9.78.123、LightGBM 4.6.0、chronos-forecasting 3.0.0。没有修改原模型权重、原策略配置或桌面原说明，没有向交易所发送订单。')
    paragraph('**可直接打开的本地结果**')
    for label,files in [('仓库',[('项目索引 CSV','project_index.csv'),('README 版本清单','github_sources.json')]),
                        ('预测',[('首轮规则','plan.json'),('逐窗预测','predictions.csv'),('误差分项','forecast_metrics.csv'),('三版本原始误差','legacy_comparison.csv')]),
                        ('回测',[('策略表现','replay.csv'),('订单明细','simulated_orders.csv'),('持仓对照','timing_diagnostic.csv'),('引擎核验','backtrader_verification.json')]),
                        ('补测',[('Chronos-2 预测','supplement_chronos2/forecast_metrics.csv'),('Chronos-2 回放','supplement_chronos2/replay.csv'),('总核验','study_audit.json')])]:
        log.append('- '+label+'　'+' · '.join(link(title,OUT/f) for title,f in files))
    log.append('')
    paragraph('本地链接指向工作区。以下命令在该电脑的 PowerShell 中使用现有行情、依赖和权重离线复核。脚本会重新写入本次补充实验的派生文件。若只需查阅，直接打开上方结果即可。')
    log.extend(['```powershell',f"Set-Location -LiteralPath '{HERE.parents[1]}'",
        '$python = "$HOME\\kronos-gpu\\Scripts\\python.exe"',"$env:PYTHONDONTWRITEBYTECODE = '1'",
        "$env:PYTHONUTF8 = '1'","$ErrorActionPreference = 'Stop'",
        "foreach ($part in @('xau_snapshot','archive','study_data','compare','replay','checks','chronos2','finish','report')) {",
        '    & $python "work/kronos_research/github_$part.py"',
        '    if ($LASTEXITCODE -ne 0) { throw "Failed $part" }','}', '```',''])
    paragraph('**下一次验证**　先记录固定时点、原始预测、校准预测和简单基线，等 120 小时到期再统一评分。保留所有未命中记录。此次新增时段只有 7 个起点，尚不足以据此替换模型或确认长期盈利。')
    out=OUT/TITLE
    out.write_text('\n'.join(log),encoding='utf-8')
    print(out,sha(out),len(catalog),Counter(x['status'] for x in catalog))


if __name__=="__main__":
    main()
