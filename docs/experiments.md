# 实验记录

每一项保留使用的时间、数据、基线、结果与局限。过去查看过实绩的时间段均属于探索性复核。

| 记录 | 观察与决定 | 证据 |
| --- | --- | --- |
| 早期纠错 | 1.354% 来自收缩系数为零，不能说明三个模型打平。46 行旧回测可能泄漏同日未到期标签。空价格基线也会算出错误的 100% | [原始核验](../outputs/kronos-two-year-2026-11-02/external-script-audit.md) |
| 11 月 2 日 | 冻结每币 17,520 根小时线，分配 24 个校准日期、6 个验证日期和 18 个测试日期。五段收缩依次为 0.50、0.85、0.75、0.80、0.50 | [选择过程](../outputs/kronos-two-year-2026-11-02/selection.json) |
| 11 月 11 日 | 早期微调的验证损失高于原模型。回测路径误差低于原始 SC8，仍略高于价格不变 | [微调与回放](../outputs/kronos-two-year-2026-11-02/experiments/optimization-review-20261111.md) |
| 12 月 25 日 | 增加 35 天测试。保留中间 15 天单独核验，避免与存档前瞻重合。LightGBM、Chronos 与原始模型均有记录 | [模型对比](../outputs/github-kronos-study-20261225/forecast_metrics.csv) · [存档到期核对](../outputs/github-kronos-study-20261225/saved_forecasts.csv) |
| 12 月 27 日 · 收藏 | 从加星的交易项目中测试滚动校准与均线过滤。滚动系数没有改变这 50 个窗口的模拟持仓 | [来源](../outputs/kronos-stars-20261227/starred_sources.json) · [校准时间](../outputs/kronos-stars-20261227/audit.csv) · [审计](../outputs/kronos-stars-20261227/verification.json) |
| 12 月 27 日 · 多因子 | 融合在最近 7 期有改善，剔除 11 月 17 日一期，优势消失。过滤器模拟收益变化也仅由一期 ETH 造成 | [实验报告](../outputs/kronos-factors-20261227/report.md) |
| 12 月 27 日 · 前瞻 | 本机 GPU 已生成两个币种的 64 路样本，只使用收盘价。模型生成的 OHLC 中，BTC 有 8 根、ETH 有 15 根高低关系异常，每币总计 7,680 根 | [原预测清单](../outputs/kronos-forward-20261227/forecast_manifest.json) |

## 逐项检验

[预先记录的顺序和比较规则](../outputs/kronos-series-20261227/plan.json) 覆盖分币训练、方向与幅度、历史扩展、资金数据、多周期、前瞻追踪、微调和采样。优先比较相同测试日期，所有修改以独立记录追加。
