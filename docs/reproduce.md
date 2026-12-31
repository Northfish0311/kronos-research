# 复现与数据边界

在仓库根目录用 Python 3.12 运行。完整性校验仅需要标准库。回放依赖见 [requirements.txt](../requirements.txt)。运行旧版派生表重建脚本时，建议用独立工作副本，保留原始哈希。

~~~powershell
python -B verify.py
python -m pip install -r requirements.txt
python -B -X utf8 work/kronos_research/score_forward_20261227.py --status
~~~

## 在三个系统复核存档

公开仓库保留原有 Ubuntu 自动检查。有写入权限的协作者可在 [Cross-platform research check](https://github.com/Northfish0311/kronos-research/actions/workflows/cross-platform.yml) 点击 **Run workflow**，选择 `main` 运行一次。工作流仅手动触发，在 GitHub 的 Linux、Windows 和 macOS 标准运行器上并行检查 Python 语法并运行 `verify.py`。每个任务限时 10 分钟，若仓库转为私有则跳过。

macOS 默认使用 `macos-latest`。遇到运行器容量不足时，可以在手动界面选择 `macos-15-intel`，实际架构见压缩包中的 `verification.txt`。任务通过后可在运行页面的 **Artifacts** 中按系统下载压缩包，保留 7 天。解压后打开 `metals.html` 查看金银逐窗对比，`monthly-seeds.html` 看五年月度比较，`eth-seeds.html` 看随机种子复测，`eth-review.html` 看逐小时回放。另附第 26 至 28 项的报告、协议和选定结果表。各平台的任务摘要列出了文件的 SHA-256，方便交叉比对。

第 29 至 31 项的报告和表格也随压缩包提供。用浏览器打开 `metals-history.html` 即可按年份、品种和预测日期查看第 29 项的误差。工作流使用已保存的预测，不下载模型、不重新采样，也不签发新的前瞻预测。

## 复算金银历史、金银比和区间

1. 执行 `python -B -S -X utf8 verify.py`，从存档中的终点采样复核 29 至 31 项。需要 Python 3.12 标准库。第 29 项另核对交易时钟、已实现收益、218 条复用预测及图表。第 30、31 项按过去可用的样本重新拟合。三项都是历史检验。
2. 执行下列命令，在一次性副本中删除待重建的表格，重新生成并与原表逐列比较。完整回放使用仓库级依赖。

~~~powershell
python -B -X utf8 -c "import replay; replay.run(['29_metals_history','30_metals_ratio','31_metals_intervals'])"
~~~

3. 重新运行推理时，需要按 [第 28 项数据清单](../outputs/kronos-series-20261227/28_metals/inventory.json) 准备本地 `XAUUSD_H1.csv` 和 `XAGUSD_H1.csv`。两张表均由 `prepare_metals.py` 从已取得的对应原始文件生成，详见[第 28 项](../outputs/kronos-series-20261227/28_metals/report.md)。脚本仅在两个文件的 SHA-256 与研究快照相同的情况下运行。第 29 项按 UTC 对齐时间，不依赖预先合并的行情表。不要把券商报价、期货或代币混入这个快照。

~~~powershell
python -B -X utf8 work/kronos_research/series_29_paths.py --verified DATA_DIR --output scratch/repeat-29.json
~~~

使用已缓存的指定版本权重、CUDA 环境和模型依赖。默认按协议、程序和模型标识保留中间结果，可用 `--cache` 指向另一个空目录独立重跑。命令生成 527 对新预测，复核并复用第 28 项的 109 对。校准和评分脚本只读已发布的 `29_metals_history/endpoints.json`。若要评估自己的重跑结果，先复制项目，在副本里替换该文件并运行各评分脚本。新结果应单独标注，原始核验清单会检测到这项变化。

## 数据与权重

- [现货 K 线](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints) 以 UTC 开盘时刻索引。t 时刻预测最后一根输入为 t−1 小时开盘的 K 线，目标为 t+h−1 小时开盘的 K 线收盘价。只允许在发出时已经到期的标签参与拟合。
- BTC 和 ETH 的两年数据、后续 1,200 根小时线、逐窗快照、种子和样本在 outputs 下。保留原始快照哈希。早期 PAXG 与 XAU/USD 原始报价、外部工作区、旧版检查点及安装包在本地归档，仓库提供相关结果和核对说明。
- 仓库含 [上游 Kronos](https://github.com/shiyu-coder/Kronos) 的模型源码和 [MIT 许可](../work/kronos_research/vendor/LICENSE)。推理需要单独安装匹配设备的 PyTorch、[模型依赖](../requirements-model.txt) 和 [engine.py](../work/kronos_research/engine.py) 中指定修订的 Hugging Face 权重。旧机使用 Python 3.12.10、PyTorch 2.13.0+cu126 和 MX250。权重文件不进入 Git。
- 标准库校验重算五日误差并验证快照摘要。模型复算还需要已有采样或权重。LightGBM、Chronos、早期外部脚本等保留历史结果，完整的外部数据下载和附加模型环境不随仓库分发。
- 原始误差、校准误差、路径误差和方向命中均单列。冻结输入的散列用于发现文件变化，无法证明预训练期未接触过历史行情。

[研究全文](kronos.md) · [实验日志](experiments.md) · [项目首页](../README.md)

## 逐项复算

保留工作目录中的原始记录。先安装基础依赖，再运行离线复算。临时副本只含存档和研究脚本，计算完成后逐列比对输出。浮点数按绝对误差 1e−8 或相对误差 1e−10 核对。

原始输入摘要按 Windows 的 CRLF 换行计算。当前离线复算程序显式保留这个格式，避免同一份输入在不同系统上产生不同摘要。历次核验清单中的程序摘要指向生成当时的版本，保留[格式修订前的存档](https://github.com/Northfish0311/kronos-research/tree/a97ae1f4f53e0ec7c35f465acee5b88ce306c52d)以供比对。

~~~bash
python -B replay.py
python -B replay.py --only 01_assets
python -B work/kronos_research/series_06_forward.py status
~~~

- 第 01、02 项从存档行情、已核验的采样和特征表重新训练回归或分类模型。第 04 项用已经提取的主动买卖、资金费率和持仓量特征，重新拟合所有对照。原始合约归档由 [Binance](https://data.binance.vision/?prefix=data/futures/um/daily/metrics/) 提供，实际使用的文件摘要和特征时间在实验目录。重建特征还需要按现货 meta 清单获取带主动买入字段的原始分页。
- 第 03 项扩展行情为抽样的 520 小时窗口，存在缺口的原始行也保留。第 05 项从第 03 项和 2026 年的采样复算五个周期的实际误差。每个周期使用同一批日期。
- 第 06 项的离线测试验证时钟和评分。运行 `series_06_forward.py score` 只在到期后取数；`cycle` 还会在旧预测完成后调用本机 CUDA 与已有权重生成下一批。命令从仓库根目录使用 `work/kronos_research/` 前缀。原首批清单只记录行情截止时刻，后续批次追加实际生成时间。

- 第 07 项从 72 个存档逐窗样本分别检查 small 和 base 的原版、验证所选轮次和第 1 轮。第 08 项用旧样本复核三种原版模型，再用第二批 50 个样本重算 16 至 128 路的差异。两项可在没有显卡和权重的环境复算指标。
- 第 09 项从两组开发期和测试期的原始 64 路样本复算分组、概率和现货模拟成本。单独运行 `python -B replay.py --only 09_probability`。标准库校验另从表格重算平滑概率、交易延迟、双边扣费、Brier 分数和剔除最佳日期的影响。

- 第 10 项用 `python -B replay.py --only 10_dynamic` 重算逐期概率，遮住每个时点尚未到期的标签并核对输出。第 11 项用 `python -B replay.py --only 11_regime` 重建 192 个窗口的行情状态，并验证去掉未来行情后的分类一致。两项均保留第 09 项固定校准的对照值。[结果与局限](dynamic.md)

## 盘口、风险与长上下文

完整的 `python -B replay.py` 会在临时目录重建第 12 至 18 项的 CSV，最后执行前瞻保护测试和盘口边界测试。单项命令中的目录名与实验编号对应。测试程序会模拟到期时间和接口返回，不会修改真实前瞻或连接交易账户。

~~~bash
python -B replay.py --only 12_ofi
python -B replay.py --only 13_ev
python -B replay.py --only 14_relative
python -B replay.py --only 15_risk
python -B replay.py --only 16_context
python -B replay.py --only 17_intervals
python -B replay.py --only 18_replication
~~~

- 第 12 项离线使用保存的小时 OFI 统计和样本。若需从头重建，在独立工作副本里将该实验目录移到副本外，再建立同名目录并仅放回原 `protocol.json`。运行 [series_12_quotes.py](../work/kronos_research/series_12_quotes.py) 读取免费首日归档。若出现限流，请等待数据服务恢复再续传。所有记录完成后运行 [series_12_paths.py](../work/kronos_research/series_12_paths.py) 和 [series_12_ofi.py](../work/kronos_research/series_12_ofi.py)。不要公开原始报价、重定向地址或包含临时签名的异常日志。
- 第 13 至 15、17 项以第 09 项所用的同一批路径和小时线为基础。标准库另从行情复算逐小时净值及回撤，从已保存的误差和尺度复核区间排名。离线回放重建样本特征、概率拟合与日期配对的重采样区间。
- 第 16 和 18 项离线重算需保留全部样本。若要重新生成，使用已装模型依赖和原版权重的独立副本，先分别将第 16、18 项原目录移到副本外，各自新建同名目录并只放回原 `protocol.json`。依次运行下面的 GPU 命令。不同硬件、库版本或随机数实现可能使逐值核对失败，遇到差异应保留原存档排查。

~~~bash
python -B work/kronos_research/series_16_paths.py
python -B work/kronos_research/series_16_context.py
python -B work/kronos_research/benchmark_static.py outputs/kronos-series-20261227/16_context/cache_benchmark.json
python -B work/kronos_research/series_18_replication.py --generate
~~~

已有完整存档时，可单独运行 `python -B work/kronos_research/benchmark_static.py my-timings.json --limit 2` 做一次双币 GPU 检查。去掉 `--limit 2` 才会重算 50 个窗口的两种上下文。程序拒绝覆盖原计时文件。运行 `python -B plot_context.py` 可重绘[长上下文图](context.png)，所需字体与下方说明相同。

## 19 至 22 项的历史回放

[逐小时复盘和五年检验](paths.md)包含分母、费用和重叠说明。仓库自带推理样本。以下命令从项目根目录运行。四项回放不下载数据，也不调用显卡。最后一条命令重新生成独立 HTML，直接用浏览器打开本地文件。

~~~bash
python -B replay.py --only 19_excursions
python -B replay.py --only 20_history
python -B replay.py --only 21_barriers
python -B replay.py --only 22_strength
python -B work/kronos_research/plot_excursions.py
~~~

- 19 和 21 从第 16、18 项的原始预测和小时线重算。第 19 项的小时编号按这根 K 线开盘距发出时间计算，第 21 项按收盘距发出时间计算。首根入场后 K 线为 `[t+1h, t+2h)`，对应编号 1 和 2。复盘页显示入场后第 1 小时。
- 20 先用 `[t−1024h, t+120h)` 检查两币连续性，预测只读 t 之前的上下文。取 `[t, t+1h)` 收盘作模拟入场价。样本元数据含模型、词表、种子、输入摘要和协议摘要。运行 `python -B verify.py` 可离线检查日历、样本、价格、模拟成本和配对平均差。完整回放还会检查上下文哈希，重算 10,000 次按日期配对抽样的区间。第 03 项没有对照时 `changed_03` 记为 −1。
- 22 只读 21 的持有到期结果。跌幅与门槛相等时不入场，无信号日期按零计入每日期均值。各自删去最佳一笔、统一删去同一日期是两种不同的敏感性检查。

若要从原模型重新生成第 20 项，使用独立工作副本。保留第 03、09、16、18 项和原两年数据及扩展行情。将副本中的 `outputs/kronos-series-20261227/20_history` 原目录另存，创建同名目录并放回原 `protocol.json`。把存档中的 `BTCUSDT.csv`、`ETHUSDT.csv` 和 `sources.json` 也放回即可跳过第一条联网命令。第二条命令需要 CUDA 与匹配的模型权重，可从已核对的采样文件继续。第三条命令完成评分。重新下载可能遇到交易所历史修订，先核对来源和重叠记录。

~~~bash
python -B work/kronos_research/series_20_data.py
python -B work/kronos_research/series_20_paths.py
python -B work/kronos_research/series_20_history.py
~~~

## 23 和 24 项的离线复测

在仓库根目录运行。第一条用 Python 标准库核对路径元数据、输入、价格、样本量、评分与离线图。后两条在临时副本中重建表格，沿用上文的回放依赖。

~~~bash
python -B verify.py
python -B replay.py --only 23_seeds
python -B replay.py --only 24_stress
~~~

第 23 项对 53 个日期统一比较三批。原批保留在第 16、18 项，第 23 项目录只有 116 个新增批次。合并后的 192 路是三批各 64 路等权平均。初始幅度接近零的 5 天额外复测，结果仅进诊断列。第 24 项使用第 20、23 项原始价格，单独计算每组的固定名义金额模拟盈亏。离线查看[逐日对比](eth-seeds.html)和[压力场景](seeds.md)。

若要实测 CUDA 重新采样，在独立工作副本中把 `outputs/kronos-series-20261227/23_seeds` 另存到副本外，创建同名空目录并仅放回原 `protocol.json`。保留第 16、18、22 项完整记录。使用与存档相同的模型、权重、GPU 和推理环境运行，脚本会核对设备与缓存基准。第一条命令中断后可以继续，第二条生成新评分。不要用新推理值覆盖已核验的存档。

~~~bash
python -B work/kronos_research/series_23_paths.py
python -B work/kronos_research/series_23_seeds.py
~~~

## 25 项五年月度复测

先用标准库检查原始小时线、每个样本的上下文与随机种子、所有终点价、五张表和离线页面。第二条命令使用上文的回放环境，在临时副本重建全部 500 行，含重抽区间。第三条可单独运行五个边界测试。复算不下载权重。

~~~bash
python -B verify.py
python -B replay.py --only 25_monthly_seeds
python -B replay.py --only 26_cost
python -B replay.py --only 27_ashare
python -B replay.py --only 28_metals
python -B work/kronos_research/test_monthly_seeds.py
~~~

若要重新跑 GPU，在独立工作副本里将 `outputs/kronos-series-20261227/25_monthly_seeds` 另存，创建同名空目录，仅放回原 `protocol.json`。保留完整第 20 项与原始行情，使用匹配的 CUDA、模型和分词器版本。下列命令依次生成新增两批样本、评分、生成对比页。生成可从已验证的样本继续。新环境可能改变随机输出，请将新结果和原存档分开保管。

~~~bash
python -B work/kronos_research/series_25_paths.py
python -B work/kronos_research/series_25_monthly_seeds.py
python -B -S work/kronos_research/plot_monthly_seeds.py
~~~

## 从权重重新训练

离线复算只审计保存的预测和验证损失。若要重训，请在独立的工作副本中把 `outputs/kronos-series-20261227/07_base` 和 `07_small` 原样移到副本外保存。训练程序使用全新输出目录，比较阶段拒绝覆盖已有核验清单。检查点存放在 Hugging Face 本地缓存，按 [engine.py](../work/kronos_research/engine.py) 的 PINS 表匹配仓库修订。以下命令在该工作副本根目录运行，需要 CUDA 环境。

~~~bash
python -B work/kronos_research/series_07_heads.py small train
python -B work/kronos_research/series_07_heads.py small compare
python -B work/kronos_research/series_07_heads.py base train
python -B work/kronos_research/series_07_heads.py base compare
~~~

双输出层权重写入相应的 raw 目录，由 Git 忽略。新环境下显卡、浮点运算和随机数实现可能影响逐条采样。绘图可另装 Matplotlib 后运行 `python -B plot_comparison.py`。若系统没有可用中文字体，用环境变量 `KRONOS_CHINESE_FONT` 指定字体文件。
