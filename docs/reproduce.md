# 复现与数据边界

在仓库根目录用 Python 3.12 运行。完整性校验仅需要标准库。回放依赖见 [requirements.txt](../requirements.txt)。运行旧版派生表重建脚本时，建议用独立工作副本，保留原始哈希。

~~~powershell
python -B verify.py
python -m pip install -r requirements.txt
python -B -X utf8 work/kronos_research/score_forward_20261227.py --status
~~~

## 数据与权重

- [现货 K 线](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints) 以 UTC 开盘时刻索引。t 时刻预测最后一根输入为 t−1 小时开盘的 K 线，目标为 t+h−1 小时开盘的 K 线收盘价。只允许在发出时已经到期的标签参与拟合。
- BTC 和 ETH 的两年数据、后续 1,200 根小时线、逐窗快照、种子和样本在 outputs 下。保留原始快照哈希。早期 PAXG 与 XAU/USD 原始报价、外部工作区、旧版检查点及安装包在本地归档，仓库提供相关结果和核对说明。
- 仓库含 [上游 Kronos](https://github.com/shiyu-coder/Kronos) 的模型源码和 [MIT 许可](../work/kronos_research/vendor/LICENSE)。推理需要单独安装匹配设备的 PyTorch、[模型依赖](../requirements-model.txt) 和 [engine.py](../work/kronos_research/engine.py) 中指定修订的 Hugging Face 权重。旧机使用 Python 3.12.10、PyTorch 2.13.0+cu126 和 MX250。权重文件不进入 Git。
- 标准库校验重算五日误差并验证快照摘要。模型复算还需要已有采样或权重。LightGBM、Chronos、早期外部脚本等保留历史结果，完整的外部数据下载和附加模型环境不随仓库分发。
- 原始误差、校准误差、路径误差和方向命中均单列。冻结输入的散列用于发现文件变化，无法证明预训练期未接触过历史行情。

[研究全文](kronos.md) · [实验日志](experiments.md) · [项目首页](../README.md)
