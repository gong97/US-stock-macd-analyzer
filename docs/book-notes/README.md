# 读书笔记

原书在 `C:\Users\gong_\OneDrive\Documents\inversting books`，文字版已提取到 `C:\MGCode\book-text\`（不在仓库里）。扫描版暂不读。《因子投资：方法与实践》原书还没找到，笔记来自用户贴的 §4.3 原文和一份 GitHub 学习笔记。

原则：书中的规则只当**待检验的假设**，过了置换检验才算数。每份笔记都把书中主张和两个仓库的研究账本（`A:` = Macd-Qlib-Analyzer，`US:` = 本仓库）对照。

| 书 | 结论 | 候选 |
|---|---|---|
| [Elder《交易为生》](elder-trading-for-a-living.md) | 背离、MACD 交叉等规则已被否定；三重滤网的结构（长周期定方向、短周期等回调）没测过 | 三重滤网（仅美股，先验弱） |
| [Chan《Quantitative Trading》](chan-quantitative-trading.md) | 方法论大部分项目已经做到；**交易成本是盲点**，已确认的边都在小盘股 | 成本后复核：反转不用跑（均值本来约 0），改为 `ml-short-cost`（已登记）；生产函数的截断测试 |
| [Ord《Secret Science of Price and Volume》](ord-secret-science-of-price-and-volume.md) | 量价规则的基础现象几乎都已被否定；增量很小 | Spring（优先级最低，不建议） |
| [Graham《证券分析》](graham-security-analysis.md) | **与已确认的估值因子方向一致**：边在贵的一端，集中持仓失败 | E5/P（多年平均收益）对 EP 的配对 IC 检验 |
| [吴迪《完胜股市》](wudi-wansheng-gushi.md) | A 股炒作套路；核心规则已被否定，依赖付费软件、不可复现 | 「抗跌率先起动」，等「低位跑赢」前瞻结果 |
| [Soros《金融炼金术》](soros-alchemy-of-finance.md) | 框架性，大多不可直接检验；A 股无中期动量 | ~~净股本扩张因子~~：A 股已测，扣规模/估值/过去涨跌后不成立（A:`share-issuance`） |
| [Lowell《Get Rich with Options》](lowell-get-rich-with-options.md) | 实战书、没有回测；「卖方胜率高」不是期望为正，卖方的边只来自波动率风险溢价——指数上存在（US:`spx-vrp`），但平值卖 put 留不住、备兑更差（US:`spx-putwrite`）。可用的是执行技术：隐含波动比自身历史、利用偏斜做价差、卖短期买远期 | 个股卖 put / 价差要买期权数据，暂不做；指数远虚值偏斜先查免费数据 |
| [石川等《因子投资：方法与实践》](shi-factor-investing.md) | A 股的价值和盈利轮流有效，解释了项目里 EP 最弱、BP 最强；估值综合分三项平均是对的；**按市值分档，大盘股里估值的边只来自 2023 年后**（更正了 value-factor 原描述） | **异常换手率：A 股扣掉反转后成立（t 4.44，大盘档也成立，A:`turnover-factor`）**；ML 之外当「不买」提示也有增量，当「卖出」不划算（A:`turnover-increment`）；~~ROE~~：A 股已测，全部股票过、大盘档不过，已被估值综合分的 EP 覆盖（A:`roe-factor`） |
