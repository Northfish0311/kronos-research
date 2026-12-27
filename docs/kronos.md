# Kronos 交易研究

2026 年 12 月 27 日更新 · 数字货币回放截至 2026 年 12 月 22 日 12:00 UTC · 仅模拟交易

**目前没有足够证据证明 Kronos 能稳定胜过价格不变的预测。** 新增 35 天里，五日终点误差分别为价格不变 **5.053%**、原固定校准 **4.996%**、滚动校准 **4.975%**。滚动校准只在 7 个日期中的 2 个优于原校准，交易决定全部相同。详见[加星项目实测](#stars)。

- **模拟交易**　旧 90 天，Kronos 原始组合赚 4.09%，低于买入持有的 21.61%，高于空仓的 0%。新增 35 天，校准组合亏 2.50%，同期持仓时间只有 21.4%。低持仓也能解释一部分亏损减少。
- **模型选择**　同一批 36 个资产窗口里，mini 的原始路径误差在三个版本中最低，仍高于价格不变。LightGBM 和两个 Chronos 模型也未在新增段的五日终点误差上超过基线。
- **黄金**　XAU/USD 现货报价只做了数据核验。早期脚本里的黄金期货和 PAXG 代币另列，不能当成国际现货黄金的预测。

本页记录原始研究。回放数据截止 12 月 22 日，前瞻预测另用 12 月 27 日的行情。最新实验见[项目首页](../README.md)。研究未连接交易账户，也未发送真实订单。

[预测误差](#forecast) · [到期核对](#maturity) · [模拟交易](#simulation) · [现货黄金](#gold) · [加星实测](#stars) · [其他项目](#projects) · [结果与复现](#verify) · [早期实验](#history) · [环境与脚本](#run) · [多因子与前瞻](#factors-forward)

<a id="forecast"></a>

## 1. BTC 和 ETH 的预测误差

### 数据与评价方式

使用币安 BTCUSDT、ETHUSDT 现货已收盘小时线。每个品种冻结两年数据 17,520 根，随后补入 1,200 根。下表的时间均为 2026 年 UTC，区间右端为截止时刻。两个币种同一天开始的窗口相关，不能都当成独立样本。

| 时段 | 起止时间 | 每个品种的小时数 | 用途 |
| --- | --- | ---: | --- |
| 旧 90 天 | 08-04 12:00 至 11-02 12:00 | 2,160 | 每币 18 个五日窗口，共 36 个，已查看过结果 |
| 中间 15 天 | 11-02 12:00 至 11-17 12:00 | 360 | 与存档预测重叠，单独核对，不并入两段回测 |
| 新增 35 天 | 11-17 12:00 至 12-22 12:00 | 840 | 每币 7 个五日窗口，共 14 个，主要规则在取数前固定 |

**终点误差**只看指定时刻的收盘价。用预测价和实际价之差的绝对值除以实际价，再对资产和日期等权平均，得到平均绝对百分比误差（MAPE），越低越好。**路径误差**先对未来 120 个小时逐时计算，再取平均。价格不变基线始终使用预测前最后一个已收盘价。

### 主对比 · Kronos-mini 每窗采样 64 次

| 方法 | 旧段 120h 终点 | 新增 120h 终点 | 新增 24h 终点 | 新增路径误差 | 新增 120h 方向 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 价格不变 | 3.338% | 5.053% | 3.096% | 5.211% | 不判方向 |
| Kronos 校准 | 3.186% | 4.996% | 3.089% | 5.185% | 9/14 |
| Kronos 原始 | 3.345% | 5.368% | 3.134% | 5.242% | 9/14 |
| LightGBM | 3.636% | 5.495% | 3.040% | 无逐时路径 | 5/14 |
| Chronos-Bolt-Tiny | 3.739% | 7.053% | 3.082% | 6.051% | 3/14 |
| Chronos-2 Small¹ | 3.361% | 8.171% | 3.380% | 6.296% | 3/14 |

校准版相对价格不变的终点误差差值为 -0.057 个百分点。按日期成对重采样 10,000 次，同一天的两个币一起抽取，描述性 95% 区间为 [-0.268, +0.239] 个百分点。区间跨过零，且只有 7 个日期。相邻窗口也可能相关。

新增 14 个资产窗口中有 10 个下跌，每次都预测下跌会命中 10 次。校准版命中 9 次。这个事后对照反映该时段跌势集中，不能外推成下一期方向。

### 分币种对比 · 新增段 120 小时终点误差

| 币种 | 价格不变 | 校准版 | 原始版 | LightGBM | Bolt-Tiny | Chronos-2¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC | 5.947% | 5.645% | 5.881% | 6.549% | 8.714% | 10.542% |
| ETH | 4.159% | 4.346% | 4.855% | 4.442% | 5.392% | 5.800% |

**ETH 的例子**　12 月 2 日开始的五天，校准版预测约 −0.42%，实际约 −12.04%。方向正确仍可能严重低估幅度。整段 ETH 的校准误差高于不变基线，不能把 BTC 的改善套到 ETH 上。

### 模型与输入

- **Kronos-mini**　输入最近 400 根小时线，取 64 条路径收盘价均值。校准时把预测价与锚点价的差乘以系数，再加回锚点价。未来五天按每 24 小时一段，依次乘以 0.50、0.85、0.75、0.80、0.50。新增窗口由本机 MX250 用 CUDA 推理，检查了缓存与完整前向计算的一致性。107,520 根生成样本中有 5,179 根的高低价关系异常，所以只使用预测收盘价，成交和估值都取真实行情。
- **LightGBM**　合并两个品种的历史特征训练，每个品种 1,237 条样本。最后一个训练标签在 8 月 4 日 04:00 已知。分别预测 24 小时和 120 小时收益。
- **Chronos**　两个版本都只用 400 根历史收盘价，取预测中位数。各模型输入不同，这里比较的是整套预测配置。

¹ [Chronos-Bolt-Tiny](https://huggingface.co/amazon/chronos-bolt-tiny) 原生预测 64 步，120 小时结果依赖库的续推。[Chronos-2 Small](https://huggingface.co/autogluon/chronos-2-small) 是查看首轮结果后追加的探索性对照，单窗口独立推理，关闭跨序列学习，可直接预测 120 步。预训练模型是否接触过相近行情无法完全排除。

### 三个 Kronos 版本 · 每窗采样 8 次

使用旧段 BTC、ETH 各 18 个窗口，按文件摘要、预测起点与种子核对缓存。收缩系数 `s=1` 保留原始输出。若设为 `s=0`，所有版本都会回到锚点价。早期把 `grid[0.0]` 的 **1.3542397557%** 当成三版模型精度的结论已撤回。

| 版本 | 资产窗口 | 路径误差 | 终点误差 |
| --- | ---: | ---: | ---: |
| 价格不变 | 36 | 2.6493% | 3.3383% |
| mini | 36 | 2.7422% | 3.3653% |
| small | 36 | 5.2587% | 7.4167% |
| base | 36 | 4.8352% | 6.3481% |

同样是 mini，8 次采样的旧段终点误差为 3.3653%，主对比使用 64 次采样，原始终点误差为 3.345%。两组结果分别保留。

### 校准与微调

上述 36 个窗口中，8 次采样的输出层微调把路径误差从 2.7422% 降至 2.6533%，仍高于基线 2.6493%。方向命中由 16/36 提高到 21/36，但验证损失从 2.7441 升至 2.7904。微调权重单独保存，未替换原权重。64 次采样的分段收缩路径误差为 2.6562%，岭回归校准为 2.7509%。这些旧窗口此前已被查看，属于探索性分析。

[三版本逐窗数据](../outputs/github-kronos-study-20261225/legacy_comparison.csv) · [分段系数](../outputs/kronos-two-year-2026-11-02/selection.json) · [优化实验复核](../outputs/kronos-two-year-2026-11-02/experiments/optimization-review-20261111.md)

<a id="maturity"></a>

## 2. 四批存档预测的到期结果

下表将事先存档的校准版预测与 120 小时后的收盘价对齐。预测和实际涨跌幅都从同一个锚点计算，时间为 2026 年 UTC。

| 预测起点 | BTC 预测 | BTC 实际 | ETH 预测 | ETH 实际 |
| --- | ---: | ---: | ---: | ---: |
| 11-03 02:00 | +1.65% | -1.77% | +1.24% | -1.05% |
| 11-06 14:00 | +1.64% | -2.76% | +0.95% | -7.97% |
| 11-06 15:00 | +1.87% | -2.61% | +1.01% | -7.81% |
| 11-11 08:00 | +1.45% | -12.27% | +2.89% | -11.99% |

四批共 8 条都预测上涨，到期全部下跌。11 月 6 日两批仅差一小时，部分预测期也彼此重叠，不能按 8 次独立试验解释。逐条平均终点误差为 8.34%，价格不变为 6.64%。[原始预测与实际价对照](../outputs/github-kronos-study-20261225/saved_forecasts.csv)。

<a id="simulation"></a>

## 3. 模拟交易与持仓对照

BTC 和 ETH 各占初始资金的一半，两个子账户独立复利，期间不做再平衡。只做多或持有现金，不借贷、不做空，不计资金费率。每个时段独立起算，表内均为扣费后的累计收益，不作年化。

- 每 120 小时检查信号。模型预测涨幅超过 0.50% 才持有，动量策略用过去 120 小时涨幅判断。连续持有时不重复下单。
- 按下一根小时线开盘价成交，买入加 0.05% 滑点，卖出减 0.05% 滑点，每边另收 0.10% 手续费。最后按收盘价模拟卖出。延迟测试只把调仓推迟到第二根开盘。
- 最大回撤按逐小时组合权益相对历史峰值计算。持仓时间取两个子账户有仓位的小时占比均值。订单按资产单独计数，含期末平仓。

### 旧 90 天 · 2026 年 8 月 4 日至 11 月 2 日

| 策略 | 组合净收益 | 最大回撤 | BTC 净收益 | ETH 净收益 | 持仓时间 | 订单 | 延迟 1h 净收益 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 空仓 | 0.00% | 0.00% | 0.00% | 0.00% | 0.0% | 0 | 0.00% |
| 买入持有 | +21.61% | -16.63% | +21.49% | +21.73% | 100.0% | 4 | +21.55% |
| 五日动量 | +18.72% | -10.38% | +14.29% | +23.14% | 41.7% | 22 | +18.13% |
| Kronos 校准 | +1.58% | -4.76% | +4.63% | -1.47% | 13.9% | 10 | +2.95% |
| Kronos 原始 | +4.09% | -12.69% | +21.46% | -13.28% | 36.1% | 22 | +5.95% |
| LightGBM | -6.37% | -6.70% | -3.33% | -9.41% | 13.9% | 10 | -5.88% |
| Chronos-Bolt-Tiny | -0.61% | -6.80% | +6.79% | -8.02% | 38.9% | 12 | -1.87% |
| Chronos-2 Small | -0.11% | -6.89% | +0.69% | -0.90% | 25.0% | 12 | +0.85% |

旧段原始信号在 BTC 上接近买入持有，ETH 却亏损 13.28%。校准版组合赚 1.58%，最大回撤为 4.76%。按组合看，两个版本都超过空仓，均低于买入持有和简单动量。

### 新增 35 天 · 2026 年 11 月 17 日至 12 月 22 日

| 策略 | 组合净收益 | 最大回撤 | BTC 净收益 | ETH 净收益 | 持仓时间 | 订单 | 延迟 1h 净收益 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 空仓 | 0.00% | 0.00% | 0.00% | 0.00% | 0.0% | 0 | 0.00% |
| 买入持有 | -25.12% | -33.24% | -30.55% | -19.70% | 100.0% | 4 | -25.19% |
| 五日动量 | -2.85% | -5.96% | -2.95% | -2.75% | 14.3% | 4 | -2.79% |
| Kronos 校准 | -2.50% | -9.42% | +0.68% | -5.68% | 21.4% | 4 | -2.35% |
| Kronos 原始 | -5.54% | -14.48% | -5.41% | -5.68% | 28.6% | 4 | -5.62% |
| LightGBM | -23.62% | -32.02% | -29.18% | -18.06% | 64.3% | 12 | -24.85% |
| Chronos-Bolt-Tiny | -23.10% | -32.11% | -30.55% | -15.66% | 78.6% | 6 | -23.41% |
| Chronos-2 Small | -11.93% | -19.05% | -13.78% | -10.08% | 71.4% | 12 | -11.02% |

**持仓时间对照**　校准版在新增段只有 4 笔订单，BTC 持有 1 个窗口，ETH 持有 2 个。保持两币联合持仓状态的次数和各自买卖次数不变，把状态重新排列，有 12 种可能。收益中位数为 -3.15%，其中 5 种优于模型，最好的也只有 -0.59%。低持仓本身就能减少这段下跌中的损失。这是事后诊断，不能证明择时能力。

阈值和费用为模拟假设。Backtrader 先固定信号，再用当根开盘价计算可买数量，固定滑点允许成交价超出当根高低价区间。回放未模拟盘口深度、最小订单量、费率等级、资金容量、部分成交或真实延迟。历史收益不代表未来收益。

<a id="gold"></a>

## 4. XAU/USD 现货黄金数据

Dukascopy 直连接口返回 HTTP 429。归档研究使用 [Market-Data-Lab 的固定版本](https://github.com/kevingtlin/Market-Data-Lab/blob/9d19afba6e1a1c2f9c4fbe85cb2fcf2778584dc7/XAUUSD_DUKASCOPY_M1_BID_ASK_README.md)，由维护者标注为 Dukascopy 的 XAU/USD 现货买卖报价。已核对 2024 年 10 月至 2026 年 9 月的 24 个月共 48 份文件（买卖双方各 24 份）和两份审计清单，尚未与第二家报价源逐笔对照。

已配对 1,013,722 条分钟买卖报价。2026 年 8 月 16 日 23:59 只有卖方报价，聚合时已排除。共 16,896 个小时有记录，其中 5,072 个小时买卖双方的报价各自保持不变，8 个小时不足 60 对报价。各月对休市时段的保留方式存在变化，原文件也缺少真实成交量和成交额。小时表保留质量标记，不补造价格或成交额。黄金未参与本轮币种收益比较，没有生成 XAU/USD 交易信号。

XAU/USD 小时表（仅本地归档） · [数据质量检查](../outputs/github-kronos-study-20261225/xau/quality.json) · [月度清单核对](../outputs/github-kronos-study-20261225/xau/audit.csv)

**早期数据来源**　Yahoo 的 `XAUUSD=X` 当时返回空值。`GC=F` 是黄金期货，存在休市时段。Binance 的 `PAXGUSDT` 是可连续交易的黄金代币，曾保存为 `xau_spot_paxg_h1.csv`。这两类数据与 XAU/USD 现货分开保存，预测结果不能相互替代。涉及休市的品种要按交易日历生成未来时间。

<a id="stars"></a>

## 5. 从我的 GitHub Stars 筛选项目

2026 年 12 月 27 日核对 [Northfish0311 的公开收藏](https://github.com/Northfish0311?tab=stars)，共 68 个仓库。其中 10 个直接涉及交易、行情或量化研究。以下按用途整理，加星时间与查阅文件的版本见 [收藏核对记录](../outputs/kronos-stars-20261227/starred_sources.json)。

**这次保留的改动是校准和回测的检查方法。** 120 小时误差略有下降，但方向命中和模拟持仓没有改善。继续保留原方案作对照，滚动校准只用于研究。两个时段的行情都已看过，本次属于探索性复核。

### 从三个收藏中取用的方法

| 加星项目 | 如何用在 Kronos 上 | 本机做了什么 |
| --- | --- | --- |
| [stefan-jansen/machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading) | [第 6 章](https://github.com/stefan-jansen/machine-learning-for-trading/blob/main/06_strategy_definition/README.md) 介绍如何按时间划分数据和隔离未到期标签 | 本地重写校准检查，24 小时和 120 小时分别拟合，同日起点的 BTC、ETH 放在一起 |
| [je-suis-tm/quant-trading](https://github.com/je-suis-tm/quant-trading) | [均线示例](https://github.com/je-suis-tm/quant-trading/blob/master/MACD%20Oscillator%20backtest.py) 用短、长简单均线的相对位置判断是否持有 | 取已收盘 24 根和 120 根小时线，每五天决策。只测均线和均线与原校准信号同时满足两种规则 |
| [mementum/backtrader](https://github.com/mementum/backtrader) | 用独立回测引擎核对模拟成交 | 实际运行 1.9.78.123 版。逐笔比对方向、时点、成交价、数量、费用和权益曲线 |

### 预测误差有没有降低

先用较早的 24 个校准日期和 6 个验证日期，之后只加入预测时已经到期的整组数据。对每个预测期，在 0 至 1 之间按 0.05 的步长选择历史终点 MAPE 最小的收缩系数，打平时取较小值。主表原配置在第 24 小时和第 120 小时的系数都是 0.50。滚动计算得到的 120 小时系数在全部 25 个测试日期均为 0.45。

| 时段与预测期 | 价格不变 | 原固定校准 | 滚动校准 | 滚动较固定的差值 | 滚动误差更小的日期数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧 90 天 · 24h | 2.018% | 1.908% | 1.889% | -0.019 个百分点 | 10/18 |
| 旧 90 天 · 120h | 3.338% | 3.186% | 3.184% | -0.002 个百分点 | 9/18 |
| 新增 35 天 · 24h | 3.096% | 3.089% | 3.105% | +0.017 个百分点 | 4/7 |
| 新增 35 天 · 120h | 5.053% | 4.996% | 4.975% | -0.021 个百分点 | 2/7 |

**新增段五日误差下降约 0.021 个百分点，但改善集中在最初两期。** 11 月 17 日、22 日起算的两期改善，随后 5 期误差都更高。按日期将两币成对重采样 10,000 次，滚动减固定的误差差值 95% 区间为 [−0.081, +0.025] 个百分点，包含零。这只有 7 个日期，区间仅作描述。第 1 节的区间用价格不变作对照，比较对象不同。

| 新增 35 天 · 120 小时终点 | 价格不变 | 原固定校准 | 滚动校准 | 方向命中（两种校准相同） |
| --- | ---: | ---: | ---: | ---: |
| BTC | 5.947% | 5.645% | 5.648% | 5/7 |
| ETH | 4.159% | 4.346% | 4.302% | 4/7 |

ETH 的误差虽比原校准低，仍高于价格不变。BTC 的滚动误差比原校准略高。系数从 0.50 调至 0.45 会缩小预测幅度，保留涨跌方向。新增段两种校准的方向命中都是 9/14。

### 双均线能否筛掉错误信号

短均线不低于长均线时，单独的均线规则持有。组合规则还要求原校准版预计涨幅超过 0.50%。均线长度由本次研究选定，与两个预测期一致，未扫描参数。其余成交、费用、资金分配和期末平仓规则与[原模拟交易](#simulation)相同。

| 规则 | 旧 90 天净收益 | 新增 35 天净收益 | 新增最大回撤 | 新增持仓时间 | 新增订单 | 新增延迟 1 小时净收益 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原固定校准 | +1.58% | -2.50% | -9.42% | 21.4% | 4 | -2.35% |
| 滚动校准 | +1.58% | -2.50% | -9.42% | 21.4% | 4 | -2.35% |
| 仅双均线 | +18.44% | -18.75% | -29.42% | 28.6% | 4 | -19.77% |
| 原固定校准和双均线同时满足 | 0.00% | 0.00% | 0.00% | 0.0% | 0 | 0.00% |

- 两段共 50 个资产窗口，固定和滚动校准作出的持有或空仓判断全部相同，因此扣费收益也相同。
- 原校准信号有 8 个持有窗口，均线有 22 个，两者交集为 **0**。组合规则全程空仓，零收益无法验证其择时能力。单用均线在两个时段的结果也相差很大。
- 本次在 CPU 上读取并核对了 110 个已保存的 mini 采样文件，每个 64 条路径。没有重新运行 GPU 推理、训练权重或发送真实订单。50 次滚动拟合均通过改动未到期结果、截断未来数据和倒序排列检查。64 次 Backtrader 资产回放与独立记账的最大归一化净值差小于 5 × 10⁻¹³，并与此前 60 行基准记录核对一致。

### 另外七个交易收藏

| 加星项目 | 对当前研究的价值和条件 |
| --- | --- |
| [Mathieu2301/TickWire](https://github.com/Mathieu2301/TickWire) | [行情源文档](https://github.com/Mathieu2301/TickWire/blob/main/docs/providers.md) 列出 OANDA 的 XAU/USD 小时线。可作为黄金第二报价源的候选，需要支持 v20 的账户及令牌，本次未连接 |
| [ccxt/ccxt](https://github.com/ccxt/ccxt) | 可用公开行情接口做跨交易所数据核对，先统一品种、时区和成交量。本次仍用原来的币安冻结数据 |
| [tatankatrading/tatanka-indicators](https://github.com/tatankatrading/tatanka-indicators) | 可参考分时成交量分布。部分指标需要逐笔或分钟数据，现有小时线不能重建这些细节 |
| [DaviddTech/ai-trading-agent](https://github.com/DaviddTech/ai-trading-agent) | 参考如何记录策略假设和测试流程，本次未接入外部交易服务 |
| [quantopian/zipline](https://github.com/quantopian/zipline) | 可作事件驱动回放的另一种实现，本次使用本机已有的 Backtrader |
| [wilsonfreitas/awesome-quant](https://github.com/wilsonfreitas/awesome-quant) | 可查回测框架的选择与验证问题，适合作为工具目录 |
| [grananqvist/Awesome-Quant-Machine-Learning-Trading](https://github.com/grananqvist/Awesome-Quant-Machine-Learning-Trading) | 可查量化机器学习论文、课程和代码，适合作为研究索引 |

### 本次实验的文件和复现方法

[实验规则](../outputs/kronos-stars-20261227/plan.json) · [拟合时间与系数](../outputs/kronos-stars-20261227/audit.csv) · [逐窗误差](../outputs/kronos-stars-20261227/scores.csv) · [分品种汇总](../outputs/kronos-stars-20261227/summary.csv) · [逐窗持仓判断](../outputs/kronos-stars-20261227/signals.csv) · [收益与回撤](../outputs/kronos-stars-20261227/paper.csv)

[按日期配对的误差差值](../outputs/kronos-stars-20261227/review.json) · [回测核验](../outputs/kronos-stars-20261227/verification.json)

本机运行下列命令只重建本节的派生表和复核文件，依赖现有冻结数据与预测缓存。[查看复核脚本](../work/kronos_research/verify_starred_methods.py)

```powershell
# 在仓库根目录执行
& 'python' -B -X utf8 .\work\kronos_research\verify_starred_methods.py
if ($LASTEXITCODE -ne 0) { throw "Kronos Stars replay failed" }
```

<a id="projects"></a>

### 此前另行调研的 30 个 GitHub 项目

以下沿用 12 月 25 日的项目调研，和上方个人收藏分开列示。30 个仓库中，Backtrader 和 CCXT 也在本次 68 个公开收藏里。表中标明本机运行、数据核验、方法参考或文档阅读的范围。

**此前调研的三个入口**　想研究预测有没有增量信息，先看 [Kronos 独立评估](https://github.com/Lavonideeer/kronos-preregistered-evaluation)。想判断少亏是否源于减少持仓，读 [Kronos 策略验证](https://github.com/TronJuan/kronos-strategy-research)。想搭建自己的研究界面，可看 [MarketForge AI](https://github.com/bryanssss/marketforge-ai)。

**项目怎么选**　想找现成的数字货币策略，可从 [Freqtrade 示例库](https://github.com/freqtrade/freqtrade-strategies) 挑一条规则，先按官方的[前视偏差检查](https://www.freqtrade.io/en/stable/lookahead-analysis/)核对，再做模拟。想拿黄金的原始报价，可直接看[双边分钟数据](https://github.com/kevingtlin/Market-Data-Lab)。这两类项目分别解决策略实现和数据问题。

#### 直接研究 Kronos

| 仓库 | 用途 | 核查范围 | 用于当前研究时的要点 |
| --- | --- | --- | --- |
| [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) | 原模型与接口 | 已运行 | 复核了旧采样，新增 14 个资产窗口由本机 GPU 跑 mini。比较时要写出采样数和收缩系数。 |
| [Lavonideeer/kronos-preregistered-evaluation](https://github.com/Lavonideeer/kronos-preregistered-evaluation) | BTC 小时线独立评估 | 方法参考 | 优先读 KRN-002。作者在 BTCUSDT 上检验给简单特征加上 Kronos 分布信息能否改善预测，结果未达到其预定门槛。使用 small 和 24 小时预测，不能代替本次 mini 五日检验。 |
| [TronJuan/kronos-strategy-research](https://github.com/TronJuan/kronos-strategy-research) | 持仓比例与择时 | 方法参考 | 研究对象是美股行业 ETF。借鉴其控制市场暴露的思路，本次另行固定币种持仓时间和订单数来检查择时。 |
| [bryanssss/marketforge-ai](https://github.com/bryanssss/marketforge-ai) | 本地研究工作台 | 文档 | 可选接入 Kronos，覆盖数据校验、滚动回测、预先登记预测。适合以后做逐期留档与复盘。 |
| [xgd561/kronos-webapp](https://github.com/xgd561/kronos-webapp) | 图形界面 | 文档 | 用于浏览预测和历史回放。采用前应检查界面展示的误差是否来自原始模型。 |

#### 模型与评估

| 仓库 | 用途 | 核查范围 | 用于当前研究时的要点 |
| --- | --- | --- | --- |
| [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) | 预训练时序模型 | 已运行 | 实际运行 Chronos-Bolt-Tiny 和 Chronos-2 Small。后者能直接输出 120 步，作为追加的探索性对照。 |
| [lightgbm-org/LightGBM](https://github.com/lightgbm-org/LightGBM) | 树模型 | 已运行 | 用历史收益、振幅、波动与相对成交量建立更简单的基准，单独训练 24 小时与 120 小时目标。 |
| [google-research/timesfm](https://github.com/google-research/timesfm) | 通用时序模型 | 文档 | 可作下一轮固定权重的预测对照。先确定模型版本、输入列和预测长度。 |
| [Nixtla/mlforecast](https://github.com/Nixtla/mlforecast) | 滞后特征与交叉验证 | 文档 | 适合扩展滚动训练。验证时应按预测期隔离标签，避免训练目标延伸到测试期。 |
| [autogluon/fev](https://github.com/autogluon/fev) | 预测评估 | 文档 | 把相同窗口、不同预测期和简单基准封装成可重复的评估任务。 |

#### 策略与回测

| 仓库 | 用途 | 核查范围 | 用于当前研究时的要点 |
| --- | --- | --- | --- |
| [mementum/backtrader](https://github.com/mementum/backtrader) | 逐笔复核 | 已运行 | 已经重放原报告 58 笔订单，复核成交、手续费、逐小时净值与回撤。 |
| [freqtrade/freqtrade](https://github.com/freqtrade/freqtrade) | 数字货币策略实验 | 文档 | 优先看回测、模拟交易和 lookahead-analysis，用以检查策略引用未来数据的问题。 |
| [freqtrade/freqtrade-strategies](https://github.com/freqtrade/freqtrade-strategies) | 现成策略示例 | 文档 | 可挑选少数规则作固定对照，先固定参数再留出测试期。作者也提醒先回测和模拟。 |
| [polakowo/vectorbt](https://github.com/polakowo/vectorbt) | 向量化回测 | 文档 | 适合批量比较信号、交易次数和费用敏感性。大规模尝试后挑最好的一组会高估效果。 |
| [nautechsystems/nautilus_trader](https://github.com/nautechsystems/nautilus_trader) | 事件驱动仿真 | 文档 | 适合需要订单事件和更细成交逻辑的研究。只有小时线时无法验证逐笔成交。 |
| [kernc/backtesting.py](https://github.com/kernc/backtesting.py) | 轻量 Python 回测 | 文档 | 快速复核单资产规则时可用，需对齐成交时刻及费用口径。 |
| [QuantConnect/Lean](https://github.com/QuantConnect/Lean) | 多资产事件驱动引擎 | 文档 | 跨市场组合、交易日历和不同品种的成交规则更复杂时再考虑。 |
| [jesse-ai/jesse](https://github.com/jesse-ai/jesse) | 数字货币回测框架 | 文档 | 适合编写自定义策略并比较参数，实验要保留最终测试段。 |
| [hummingbot/hummingbot](https://github.com/hummingbot/hummingbot) | 做市与模拟交易 | 文档 | 适合另开订单簿研究。做市问题需要买卖价差、排队和库存数据，小时收盘价不足以验证。 |

#### 现货黄金与数字货币数据

| 仓库 | 用途 | 核查范围 | 用于当前研究时的要点 |
| --- | --- | --- | --- |
| [kevingtlin/Market-Data-Lab](https://github.com/kevingtlin/Market-Data-Lab) | XAU/USD 历史报价 | 已验数据 | 本次下载固定版本中 24 个完整月的分钟买卖报价，核对清单并聚合小时表，保留静止和缺失标记。 |
| [Leo4815162342/dukascopy-node](https://github.com/Leo4815162342/dukascopy-node) | XAU/USD 下载工具 | 文档 | 上游采集工具，品种表列有 xauusd。直连接口本次返回 HTTP 429。 |
| [tomas-charvat/Dukascopy_downloader](https://github.com/tomas-charvat/Dukascopy_downloader) | Python 报价下载工具 | 文档 | 支持按买卖方向采集和本地归档。与上项使用相同的底层报价来源。 |
| [binance/binance-public-data](https://github.com/binance/binance-public-data) | 交易所历史归档 | 文档 | 可用于对照日包、月包和校验文件。此次数字货币增量取自币安公开现货 REST 接口。 |
| [ccxt/ccxt](https://github.com/ccxt/ccxt) | 跨交易所接口 | 文档 | 可用于对比不同交易所的公开行情，先统一现货品种、时间戳和成交量口径。 |

#### 其他交易方向

| 仓库 | 用途 | 核查范围 | 用于当前研究时的要点 |
| --- | --- | --- | --- |
| [microsoft/qlib](https://github.com/microsoft/qlib) | 因子研究与机器学习 | 文档 | 更适合第 7 节的股票横截面任务。需使用当时的成分股与可用信息，单独评估排序能力。 |
| [vnpy/vnpy](https://github.com/vnpy/vnpy) | 中文量化框架 | 文档 | 适合研究多因子和事件驱动交易。可对照 vnpy.alpha 的特征定义。 |
| [akfamily/akshare](https://github.com/akfamily/akshare) | 金融数据接口 | 文档 | 可核对第 7 节的 A 股数据口径。前后复权、成分股生效日与停牌需分别记录。 |
| [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL) | 强化学习实验 | 文档 | 适合研究仓位决策。先验证交易环境与成本，再与规则策略对照。 |
| [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) | 多智能体研究 | 文档 | 可作新闻、基本面报告研究工具。评估信号时应保留当时可读的资讯时间戳和数据成本。 |
| [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) | 金融文本模型 | 文档 | 可以研究文本情绪对价格特征有没有增量价值，须按消息实际可见时间回放。 |

<a id="verify"></a>

## 6. 核验记录与复现命令

### 已完成的核验

用[币安公开归档](https://github.com/binance/binance-public-data)的 11 月整月包及 12 月 2 日、7 日、22 日日包，与接口数据逐行核对。两币合计 1,560 根重叠小时线的开高低收、成交量和成交额一致，8 个压缩包均通过官方摘要核验。两种获取方式属于同一交易所。[归档核对记录](../outputs/github-kronos-study-20261225/binance_archives/crosscheck.json)。

原 90 天回放使用本地 Python、NumPy 和 pandas。独立脚本按连续持仓区间重建资金曲线，检查了 5 种策略的分资产收益、回撤、订单和逐小时权益，最大差约 8.9 × 10⁻¹⁴。原回放和 独立复现目录（仅本地归档） 中的结果、信号、订单、权益、复核文件逐字节一致。

随后核对了冻结数据和历史预测缓存。主实验按 7 种策略、2 个资产、2 个时段和 2 种延迟跑了 56 次 Backtrader 资产回放，追加模型另跑 8 次。原报告 58 笔订单的方向、时间、数量、费用与价格均通过核对。全部组合净值用另一套逐段持仓算法复算，最大归一化净值差低于 5 × 10⁻¹³。计算一致只能说明规则实现相符。

数据源为[币安现货 K 线接口](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints)，不涉及私有账户。使用本机原有 Python 环境和项目内隔离的 Backtrader 1.9.78.123、LightGBM 4.6.0、chronos-forecasting 3.0.0。这些实验保留了原始权重和策略配置。

### 本地结果

- 旧回放　[汇总](../outputs/kronos-two-year-2026-11-02/experiments/paper_backtest_20261111/results.json) · [信号](../outputs/kronos-two-year-2026-11-02/experiments/paper_backtest_20261111/signals.csv) · [订单](../outputs/kronos-two-year-2026-11-02/experiments/paper_backtest_20261111/orders.csv) · [权益](../outputs/kronos-two-year-2026-11-02/experiments/paper_backtest_20261111/equity.csv) · [独立复核](../outputs/kronos-two-year-2026-11-02/experiments/paper_backtest_20261111/verification.json)
- 仓库　[项目索引 CSV](../outputs/github-kronos-study-20261225/project_index.csv) · [README 版本清单](../outputs/github-kronos-study-20261225/github_sources.json)
- 预测　[首轮规则](../outputs/github-kronos-study-20261225/plan.json) · [逐窗预测](../outputs/github-kronos-study-20261225/predictions.csv) · [误差分项](../outputs/github-kronos-study-20261225/forecast_metrics.csv)
- 回测　[策略表现](../outputs/github-kronos-study-20261225/replay.csv) · [订单明细](../outputs/github-kronos-study-20261225/simulated_orders.csv) · [持仓对照](../outputs/github-kronos-study-20261225/timing_diagnostic.csv) · [引擎核验](../outputs/github-kronos-study-20261225/backtrader_verification.json)
- 补测　[Chronos-2 预测](../outputs/github-kronos-study-20261225/supplement_chronos2/forecast_metrics.csv) · [Chronos-2 回放](../outputs/github-kronos-study-20261225/supplement_chronos2/replay.csv) · [总核验](../outputs/github-kronos-study-20261225/study_audit.json)

### 复现旧 90 天回放

以下 PowerShell 命令使用本机冻结行情和缓存，按时间戳创建新目录。只读结果时，直接使用上方链接即可。

```powershell
# 在仓库根目录执行
$python = 'python'
$root = 'outputs/kronos-two-year-2026-11-02'
$out = "$root/experiments/paper_backtest_reproduce_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python work/kronos_research/paper_strategy_backtest.py --root $root --out $out
if ($LASTEXITCODE -ne 0) { throw "Backtest failed" }
& $python work/kronos_research/verify_paper_backtest.py --root $root --out $out
if ($LASTEXITCODE -ne 0) { throw "Verification failed" }
```

### 复核 GitHub 对照实验

完整模型对照另需外部权重与行情原始文件。见[复现范围](reproduce.md)。

**后续验证**　预先固定规则和预测时间，逐期保存原始预测、校准预测和简单基线，等 120 小时到期后再统一评分。保留全部未命中记录，按资产报告净收益、回撤和换手成本。

<a id="history"></a>

## 7. 早期实验与已知限制

以下保留 2026 年 11 月 1 日至 12 月 5 日的 DeepSeek Harness / WorkBuddy 记录。它们使用不同脚本、样本和采样数，和前面的 BTC、ETH 双币回放分开解读。

### BTC、ETH 与 PAXG · 旧版 120 小时路径误差

mini 使用 400 根历史小时线、8 次采样。尽管下载了约两年数据，每个品种实际只取末尾 18 个五日窗口。表中指标按 120 个小时取平均。

| 旧版计算方式 | 资产窗口数 | 价格不变 | 原始模型 | 收缩后 | 收缩系数 |
| --- | ---: | ---: | ---: | ---: | --- |
| 同一批样本选系数并评分 | 54 | 2.190% | 2.326% | 2.161% | 0.30 |
| 按行滚动拟合，跳过前 8 行 | 46 | 2.289% | 2.391% | 2.261% | 中位数 0.125 |

**第二行存在前视偏差。** `kronos_oos.py` 按起点排序后用 `df.iloc[:i]` 拟合。排在前面的同一时点其他品种，其未来 120 小时价格在预测时尚未揭晓。收缩在 46 行中有 20 行优于原始预测，但这组汇总不能证明严格样本外改善。重新评估时须按预测起点分组，只用届时已到期的标签拟合，各个预测期分别校准。

[旧脚本核查记录](../outputs/kronos-two-year-2026-11-02/external-script-audit.md) · 原始汇总（仅本地归档） · 逐行结果（仅本地归档）

### 早期三模型子集 · 18 个窗口、8 次采样、s=1

| 模型 | 路径 MAPE | 90% 自助法区间（%） |
| --- | ---: | --- |
| 不涨不跌 | 2.365% | [1.372, 3.741] |
| mini | 2.556% | [1.514, 3.865] |
| small | 5.441% | [3.283, 7.886] |
| base | 该子集未完成（约 5 分钟/窗） | — |

此表仅保留早期记录。`kronos_model_raw.py` 按排序每隔 3 行取样，在每个时点有三个品种时可能只选中同一品种。旧脚本还为 small、base 配了 mini 的分词器和上下文，旧缓存只核对条数。比较版本时以[第 1 节的 36 窗口同条件复核](#forecast)为准。

### 短期预测 · mini 每窗采样 8 次，每个预测期 54 个资产窗口

| 预测期 | Kronos 路径误差 | 价格不变 | 终点方向命中 |
| --- | ---: | ---: | ---: |
| 6h | 0.866% | 0.836% | 42.6% |
| 12h | 1.027% | 0.956% | 38.9% |
| 24h | 1.157% | 1.135% | 53.7% |
| 48h | 1.497% | 1.450% | 59.3% |

四个预测期的路径误差都高于价格不变。短期逐项指标（仅本地归档）

### A 股 · 上证指数 20 个交易日预测

使用 AKShare 日线真实成交额，mini 每窗采样 8 次。各组检验窗口不同，以下为早期存档。

- **184 个滚动窗口（2011–2026）**　Kronos 误差 3.775%，基线 2.804%，其中 63 个窗口优于基线。预测与实际 20 日涨跌幅相关系数为 −0.040，方向命中率 51.6%。
- **分段实验**　原始 3.767%，拟合收缩 2.779%（172 窗），MA60 门控 3.262%，波动缩放 3.882%，分状态收缩 2.778%，基线 2.804%。
- **预测区间**　第 5 至第 95 百分位区间的名义覆盖率为 90%，实际仅 31.5%。平均宽度 6.83%，历史波动区间宽度 15.56%，实际涨跌幅绝对值均值为 3.97%。预测分散度与实际波动的相关系数为 0.176，波动率基线为 0.217。
- **微调留出期**　2024 年 5 月至 2026 年 10 月共 30 窗，微调后误差 2.642%，原始 3.054%，不变基线 2.406%。微调后和原始的方向命中率分别为 46.7% 和 36.7%，微调后有 13 窗优于基线。

### A 股 · 沪深 300 截面排序

从沪深 300 前 100 只股票取 Yahoo 五年日线，预测 20 个交易日，采样 4 次，温度 0.7。RankIC 衡量预测与实际收益排序的相关性。

| 日期数 | 平均 RankIC | 标准误 | t 值 | RankIC 为正的比例 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | +0.019 | — | — | — |
| 40 | +0.0024 | 0.0322 | +0.07 | 45% |
| 150 | +0.0037 | 0.0123 | +0.30 | 48%（72/150） |

8 期实验每期约 58 只。150 期覆盖 2024-04-18 至 2026-09-30，标准差为 0.1504，ICIR 为 0.02，95% 区间为 [−0.0204, +0.0277]。累计到 60 期时 t 值曾达 +2.88，到 150 期降为 +0.30，中途结果不能替代完整样本。

分段实验（仅本地归档） · 区间检验（仅本地归档） · 微调评估（仅本地归档） · 150 期 RankIC（仅本地归档）

<a id="run"></a>

## 8. 运行环境与脚本索引

参见[复现说明](reproduce.md)。旧脚本中的本机绝对路径、权重、虚拟环境和其他工作区在本机保留。

### 复核时的最后三项检查

1. 按币种、预测起点、输入摘要、权重、分词器、采样数和种子核对缓存。同样的条数不能保证是同一批预测。
2. 用价格计算基线时应传 `np.full(HL, last)`。只有用收益率表示时才传零，传入全零价格会得到 100% 误差。
3. 每个预测期使用独立的校准参数。先按日期隔离训练和测试，再检查方向、价格误差及扣费后的模拟收益，三者分开报告。

<a id="factors-forward"></a>

## 9. 多因子验证与新前瞻预测（2026-12-27）

这轮在冻结的 BTC、ETH 现货小时线上检验了市场状态、成交额和跨币走势。两种预测期分别训练，训练标签最迟在 2026-05-06 04:00 UTC 到期。验证期有 6 个日期，旧测试段有 18 个日期，新增段有 7 个日期。旧段与新增段的实绩此前已被查看，因此这些结果属于探索性复核。

| 120 小时终点 MAPE | 旧 90 天 | 新增 35 天 |
| --- | ---: | ---: |
| 价格不变 | 3.338% | 5.053% |
| 原固定校准 Kronos | **3.186%** | 4.996% |
| 仅价格特征 | 3.343% | 5.132% |
| 价格加成交量 | 3.383% | 5.065% |
| 价格加 BTC/ETH 联动 | 3.360% | 5.161% |
| 全部特征 | 3.376% | 5.098% |
| Kronos 与全部特征等权融合 | 3.257% | **4.883%** |

融合在新增段较原固定校准低 0.113 个百分点，但在旧段更差。新增 7 个日期中有 5 个较好，去掉改善最大的 11 月 17 日一期后，余下日期的平均差值变为 +0.028 个百分点。新增段全部日期都处于所选的高波动状态，现有数据不足以可靠判断分状态切换是否有效。**这轮没有证明多因子方案能稳定提高准确率。**

64 条路径的 10%–90% 采样区间在新增段只覆盖 4/14 个 120 小时真实终点。用早期窗口校准区间后覆盖 13/14 个，但平均半宽达 18.53%。价格不变加历史区间覆盖 12/14，半宽为 8.28%。采样路径的分歧尚不能直接当作可靠概率。

诊断性持仓过滤要求原校准涨幅超过 0.50%，同时至少 75% 的路径看涨。新增段它跳过 2026-11-17 的 ETH 持仓，模拟组合从 −2.50% 变为 +0.64%，最大回撤仍约 −9.43%。这次收益变化来自一个窗口。两资产各持有一个窗口的 49 种日期组合里，有 2 种收益更高。这属于事后诊断，尚不能证明能预测下一期交易结果。

### 2026-12-27 04:00 UTC 冻结的五日前瞻

从币安公开接口补齐 BTC、ETH 各 112 根已收盘小时线，并与旧数据的 10 根重叠 K 线核对。使用未修改的 Kronos-mini 权重、400 根上下文、64 次采样和先前固定的分段校准。**目标到期时间为 2027-01-01 04:00 UTC。**

| 品种 | 锚点价 USDT | 原始 Kronos | 固定校准 | 全部特征 | 等权融合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTCUSDT | 49,297.83 | 48,302.64 | **48,800.23** | 49,078.45 | 48,939.34 |
| ETHUSDT | 1,579.78 | 1,562.05 | **1,570.92** | 1,583.83 | 1,577.37 |

固定校准相对锚点分别预计 BTC −1.01%、ETH −0.56%。以上尚未到期，不能计为命中。全部特征预测在历史检验里尚未体现稳定优势，本批仅一并留档。两币的模拟持仓信号均为空仓，没有实盘操作。黄金 XAU/USD 的本地现货数据止于 2026 年 9 月，本批未生成黄金预测。

[完整实验说明](../outputs/kronos-factors-20261227/report.md) · [多因子误差表](../outputs/kronos-factors-20261227/metrics.csv) · [采样区间检查](../outputs/kronos-factors-20261227/interval_metrics.csv) · [过滤回放](../outputs/kronos-factors-20261227/uncertainty_paper.csv) · [前瞻预测清单](../outputs/kronos-forward-20261227/forecast_manifest.json) · [逐时路径](../outputs/kronos-forward-20261227/forecast_paths.csv) · [输入及权重核验](../outputs/kronos-forward-20261227/verification.json) · [到期评分脚本](../work/kronos_research/score_forward_20261227.py)

新的前瞻预测到期后，再按两个品种分别对照价格不变、原始 Kronos、固定校准、多因子和融合方案。研究仅使用公开行情和本地模拟，没有连接交易账户或发送订单。
