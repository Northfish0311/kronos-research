# Kronos 交易研究

[![研究记录校验](https://github.com/Northfish0311/kronos-research/actions/workflows/verify.yml/badge.svg)](https://github.com/Northfish0311/kronos-research/actions/workflows/verify.yml)

用同一批 BTCUSDT 和 ETHUSDT 现货小时线，检验 Kronos 的五日收盘价预测能否优于沿用最后成交价。研究以模拟回放和提前存档的预测为准。

[概率与交易成本](docs/probability.md) · [模型区别](docs/model-guide.md) · [实验记录](docs/experiments.md) · [复现步骤](docs/reproduce.md) · [历史研究全文](docs/kronos.md) · [GitHub 项目索引](outputs/github-kronos-study-20261225/project_index.csv) · [前瞻预测](outputs/kronos-forward-20261227/forecast_manifest.json)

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

**五年月度复测中，增加采样没有降低平均误差。** 从 58 个有效日期中排除与原复盘目标重叠的 12 个，ETH 的 1,024 小时版本从 64 路增加至 192 路后，46 个方向全部保持原样，看跌命中 11/21。合并后两币的 400 小时预测误差均低于 1,024 小时，但仍高于价格不变基线。[第 25 项研究](docs/monthly-seeds.md) · [下载后打开逐月对比](docs/monthly-seeds.html)

**ETH 五日预测增加采样后，方向命中数没变，平均盈亏变了。** 53 个日期里，64 路原批与 192 路合并各命中 37 次，价格 MAPE 为 5.090% 和 5.161%，价格不变为 5.116%。两组看跌都命中 17/20，但有 4 个日期方向对调，模拟空单每笔从 +3.88% 降到 +1.63%。合并组去掉最佳 5 笔后每笔为 −0.67%。[第 23、24 项复测](docs/seeds.md) · [下载后打开逐日对比](docs/eth-seeds.html)

**五年月度检验没有复现 ETH 看跌 17/20 的结果。** 2022 至 2026 年，58 个有效日期里有 46 个与原复盘五日目标不重合。1,024 小时模型看跌命中 11/21，同组 ETH 下跌 25/46。两币五日终点 MAPE 为价格不变 5.610%、400 小时 5.864%、1,024 小时 6.598%。这组历史检验不支持把长上下文看跌用于独立交易。[研究 19 至 22 与分组说明](docs/paths.md) · [下载后用浏览器打开 ETH 逐小时复盘](docs/eth-review.html)

**长上下文提高了部分方向命中，五日价格仍保留 400 小时基准。** 在 2026 年同一批 50 个窗口，1,024 小时原始模型方向命中 33 次，400 小时版命中 29 次，终点价格误差分别为 4.376% 和 3.911%。用新缓存重算两种长度，768,000 个收盘值均与存档一致。[长上下文、预测区间与 GPU 测速](docs/context.md)

在 25 个日期的现货模拟中，波动率减仓的小时收盘最大回撤为 11.11%，每币固定 25% 的回撤为 11.81%。删去最佳日期后，减仓策略累计收益从 +4.25% 变成 −5.46%。[盘口、交易成本、相对强弱与仓位](docs/spot.md)

2026 年回放中，固定校准的五日终点误差低于价格不变基线，优势主要来自 BTC。扩展到 2021 至 2024 年的 41 个完整月度日期后，原始 mini 五日方向只命中 39/82，终点误差 7.346%，价格不变为 6.885%。历史尚未证明稳定优势。[扩展回测](outputs/kronos-series-20261227/03_history/raw_metrics.csv)

| 120 小时终点平均绝对百分比误差，越低越好 | 旧 90 天 | 新增 35 天 | 25 日期合计 |
| --- | ---: | ---: | ---: |
| 价格不变 | 3.338% | 5.053% | 3.818% |
| 原始 mini | 3.345% | 5.368% | 3.911% |
| 固定校准 | 3.186% | 4.996% | 3.692% |
| 多因子等权融合 | 3.257% | 4.883% | 3.712% |

合并时每个日期等权，前后两段分别有 18 和 7 个日期。固定校准的五日方向命中为 BTC 17/25、ETH 12/25。原始 10% 到 90% 采样区间在新增段仅覆盖 4/14 个实绩。命中率、价格误差和扣费后的模拟收益分别报告。[逐窗明细](outputs/kronos-factors-20261227/forecasts.csv) · [多因子与区间实验](outputs/kronos-factors-20261227/report.md)

## 看涨的路径有多少，最后涨了几次

2026 年回放的 50 个资产窗口里，有 25 个至少六成路径看涨。该组平均看涨占比达 79.5%，五天后实际上涨 13 次。按信号后一小时买入、在五日终点卖出的假设，扣除双边手续费和滑点后，平均每笔 +0.026%。剔除表现最好的日期后，平均每笔 −0.829%。更早回放的高组仅 10/20 上涨。[概率校准、模拟成本与局限](docs/probability.md)

## 分开校准 BTC 和 ETH 有帮助吗

2026 年两币共 50 个五日窗口，固定校准的 Brier 分数为 0.2348，分币动态更新为 0.2445，加入行情分组为 0.2454，分数越低越好。单看 ETH，加入行情分组后前 18 期有改善，追加 7 期却只有 2 期改善。两种方法均留作研究对照。[分币校准与行情分组实验](docs/dynamic.md)

## 更大模型和更多采样

以相同的 18 个日期、每币每窗 8 条路径比较三种模型。small 和 base 各自冻结主干，仅训练两个输出层。四组验证均保留原版。下图列出训练后第 1 轮供复核。另用 25 个日期比较 mini 的采样次数，从 64 到 128 路的终点误差从 3.911% 降到 3.904%，两者方向均命中 29/50。[模型说明](docs/model-guide.md) · [逐项实验与复核](docs/experiments.md)

![同一组 36 个资产窗口的模型误差与方向命中，五组终点误差均高于价格不变的 3.338%](docs/model-comparison.png)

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

## 许可与来源

原创研究代码采用 [MIT 许可](LICENSE)。欢迎修改、复用和提交改进，请保留署名及许可文本。上游 Kronos 保留[原 MIT 许可](work/kronos_research/vendor/LICENSE)。第三方数据和模型权重按各自来源的条件使用。[来源说明](THIRD_PARTY.md) · [数据边界](docs/reproduce.md)
