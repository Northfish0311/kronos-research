# 对现有外部脚本的核验

检查对象：`Documents/deepseek-harness/default-workspace/` 中的用户脚本。本次新实验独立保存于 Codex 工作区。

1. `kronos_cal120.py` 和旧模型对比脚本把 `grid[0.0]` 当作模型误差。s=0 后模型项消失，只剩锚点价的恒定基线。1.3542397557% 无法证明三个模型精度相同。真正原始模型应取 s=1。
2. `kronos_cal_2y.py` 每个品种仅取末尾 18 个连续窗口。下载两年不等于验证窗口覆盖两年。本实验将 24 个校准窗口分布到较早时段，另留验证和测试期。
3. `kronos_oos.py` 将所有资产按 anchor 排序后，直接用 `df.iloc[:i]` 校准。一个时点内较早排列的资产，其未来 120 小时标签会被用于同一时点后面的资产。这些标签当时尚不可知，因此 46 行不能都称为无泄漏样本外窗口。
4. `kronos_oos.py` 的缓存只要文件存在便加载，后来的 `kronos_model_raw.py` 又只检查预测列表长度。每次重新下载数据会移动窗口，54 条旧预测不一定对应新 54 个锚点。本次缓存逐一绑定品种、输入数据哈希、锚点、权重与参数。
5. `kronos_model_raw.py` 中 `score()` 接收价格并计算 `p / last - 1`，但传给 flat 的是全零价格。它算出的基线 MAPE 恒为 100%，并非不涨不跌。恒定价格应为 `np.full(HL, last)`；若使用收益表示，则应直接传零收益而不再除以 last。
6. 同脚本给 small/base 使用 Tokenizer-2k 和 max_context=2048，违背本地官方 README 的模型搭配。small/base 应使用 Tokenizer-base 与 512；mini 使用 Tokenizer-2k 与 2048。400+120 会在末段涉及 small/base 的上下文滚动。
7. 旧 gold 文件来自 GC=F（COMEX 黄金期货）；新脚本把 PAXGUSDT（黄金代币）命名为 Gold 或 spot gold。两者都不能当作用户指定的 XAU/USD 现货。

提供的 2.289% / 2.391% / 2.261% 数字能在 `oos_summary.json` 找到，但由于第 3、4 项，不能直接作为严格样本外结论。

本次结果只采信新目录内带固定实验协议、数据哈希和逐窗口证据的重新计算。
