# 代码、模型和数据来源

| 范围 | 来源与复现信息 |
| --- | --- |
| Kronos 模型代码 | [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)，位于 [vendor/model](work/kronos_research/vendor/model)，保留[原 MIT 许可](work/kronos_research/vendor/LICENSE)和原作者署名 |
| 预训练权重与分词器 | [NeoQuasar](https://huggingface.co/NeoQuasar)，[模型修订号](work/kronos_research/engine.py)与[本次使用的摘要](outputs/kronos-forward-20261227/plan.json)可查。需按各模型来源单独获取 |
| 现货历史数据 | [Binance 现货公开接口](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints) · [公开归档说明](https://github.com/binance/binance-public-data)。保留可复核的行情子集、日期、字段和摘要 |
| 现货最佳报价 | [Tardis 的 Binance 月初样本](https://docs.tardis.dev/historical-data-details/binance)与[字段定义](https://docs.tardis.dev/downloadable-csv-files/data-types#book_ticker)。第 12 项保留小时统计、覆盖情况、公开来源和所用记录的摘要。原始逐次报价及临时下载链接不随仓库分发 |
| 黄金数据核对 | [Market-Data-Lab](https://github.com/kevingtlin/Market-Data-Lab)，见[版本和数据源](outputs/github-kronos-study-20261225/xau/manifest.json)，仓库仅含核对结果 |
| 研究工具与方法 | [参考项目索引](outputs/github-kronos-study-20261225/project_index.csv)区分了本地运行、数据核验和文档参考。Backtrader、LightGBM、Chronos 等工具各自保留其许可 |

第三方数据、模型、标识和代码按各自来源的条件使用。仓库中针对原创代码的许可不改变这些条件。
