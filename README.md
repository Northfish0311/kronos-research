# Kronos 交易研究

[![研究记录校验](https://github.com/Northfish0311/kronos-research/actions/workflows/verify.yml/badge.svg)](https://github.com/Northfish0311/kronos-research/actions/workflows/verify.yml)

用同一批 BTCUSDT 和 ETHUSDT 现货小时线，检验 Kronos 的五日收盘价预测能否优于沿用最后成交价。研究以模拟回放和提前存档的预测为准。

[研究全文](docs/kronos.md) · [实验记录](docs/experiments.md) · [复现步骤](docs/reproduce.md) · [GitHub 项目索引](outputs/github-kronos-study-20261225/project_index.csv) · [前瞻预测](outputs/kronos-forward-20261227/forecast_manifest.json)

## 一起研究

欢迎独立复算、报告失败案例或提交新方法。可以从检查某个日期的预测开始，也可以带着自己的数据和基线提出实验。[参与指南](CONTRIBUTING.md) · [登记实验或报告问题](https://github.com/Northfish0311/kronos-research/issues/new/choose) · [讨论选题](https://github.com/Northfish0311/kronos-research/discussions)

安装 Git 和 Python 3.12 后，下面三条命令可以离线复算仓库中的主要误差。克隆需要联网，复算只用 Python 标准库。

~~~bash
git clone https://github.com/Northfish0311/kronos-research.git
cd kronos-research
python -B verify.py
~~~

校验成功时可看到价格不变 3.81827%、原始 mini 3.91139%、固定校准 3.69244% 和融合 3.71228%。[贡献者可复现的问题](CONTRIBUTING.md#可以从这些问题入手)包括行情缺口、预测幅度和黄金报价质量。

## 当前结论

原固定校准的五日终点误差低于价格不变基线，优势主要来自 BTC。历史只有 25 个测试日期，同日两币可能一起涨跌，尚无稳定优势的证据。当前保留原固定校准为研究对照。

| 120 小时终点平均绝对百分比误差，越低越好 | 旧 90 天 | 新增 35 天 | 25 日期合计 |
| --- | ---: | ---: | ---: |
| 价格不变 | 3.338% | 5.053% | 3.818% |
| 原始 mini | 3.345% | 5.368% | 3.911% |
| 固定校准 | 3.186% | 4.996% | 3.692% |
| 多因子等权融合 | 3.257% | 4.883% | 3.712% |

合并时每个日期等权，前后两段分别有 18 和 7 个日期。固定校准的五日方向命中为 BTC 17/25、ETH 12/25。原始 10% 到 90% 采样区间在新增段仅覆盖 4/14 个实绩。命中率、价格误差和扣费后的模拟收益分别报告。[逐窗明细](outputs/kronos-factors-20261227/forecasts.csv) · [多因子与区间实验](outputs/kronos-factors-20261227/report.md)

## 前瞻记录

2026 年 12 月 27 日 04:00 UTC 截止，目标为 2027 年 1 月 1 日 04:00 UTC。价格单位为 USDT。保留原始与校准两套值，等待实际收盘后评分。

| 品种 | 起点收盘价 | 原始预测 | 固定校准 | 多因子融合 |
| --- | ---: | ---: | ---: | ---: |
| BTCUSDT | 49,297.83 | 48,302.64 | 48,800.23 | 48,939.34 |
| ETHUSDT | 1,579.78 | 1,562.05 | 1,570.92 | 1,577.37 |

[预测路径](outputs/kronos-forward-20261227/forecast_paths.csv) · [输入和参数核验](outputs/kronos-forward-20261227/verification.json) · [到期评分程序](work/kronos_research/score_forward_20261227.py)

## 研究范围

- 采用 [Kronos](https://github.com/shiyu-coder/Kronos) 的 mini 预训练权重，主要配置为 400 小时上下文、64 条路径、120 小时预测。small 和 base 另用匹配的分词器。
- [两年数据协议](outputs/kronos-two-year-2026-11-02/protocol.json) 说明如何分隔校准、验证和测试。下载两年数据与测试日期数分别统计。
- [模拟交易](outputs/github-kronos-study-20261225/replay.csv) 设单边手续费 0.10%、滑点 0.05%，以现金和持有作对照。研究代码仅用公开行情。
- XAU/USD 国际现货黄金单独核对，现有数据止于 2026 年 9 月。[报价核验](outputs/github-kronos-study-20261225/xau/quality.json) 与早期黄金期货、PAXG、A 股实验分开保存。

[第三方来源与许可说明](THIRD_PARTY.md) · [实验流程与数据边界](docs/reproduce.md)
