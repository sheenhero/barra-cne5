# Barra CNE5 因子模型（A 股 · 全免费数据源版）

> 把 [jackylwj/Barra_factor_model](https://github.com/jackylwj/Barra_factor_model) 的数据层从付费
> **聚宽 `jqdatasdk`** 换成 **akshare 新浪日线 + 腾讯行情**，22 个描述变量全部本地自算。
> 不需要 Wind / 聚宽 / 米筐 / iFinD 任何账号。

**版本**：v1.0.0 ｜ **Python**：≥3.9 ｜ **许可**：MIT ｜ **仓库**：<https://github.com/sheenhero/barra-cne5>

---

## 1. 目录结构

```
.
├── config.py              # 全部可调参数（区间、股票池、合成权重、窗口、限速）
├── builddb.py             # 建库：免费源取数 → 22 描述变量 → 10 风格因子 → 四个 sqlite
├── Barra_Model.py         # 纯因子组合求解、风格因子收益、统计与画图
├── barra_function.py      # WLS 截面回归（算法与原版一致，修了矩阵维度与病态问题）
├── check_single.py        # 单只股票 22 个描述变量体检 + 口径交叉校验
├── portfolio_analysis.py  # 组合/基金风格暴露（持仓法：权重 × 个股暴露）
├── fund_analysis.py       # 基金/组合风格归因（净值法：因子收益做时序回归）
├── demo_holdings.csv      # 组合输入示例
├── sw_l1.csv              # 申万一级行业（2021 版 31 个）
├── barra_cne5/            # 数据层与因子构建
│   ├── utils.py           # 日志、重试、限速、MAD 去极值、z-score、交易日历
│   ├── universe.py        # 股票池（沪深300/500/1000/全市场）+ 申万行业映射
│   ├── prices.py          # 新浪日线双轨（前复权 + 不复权）+ parquet 缓存
│   ├── fundamentals.py    # 财务摘要宽表 + 腾讯总市值 + 东财盈利预测 + PIT 对齐
│   ├── descriptors.py     # 22 个描述变量
│   └── style_factors.py   # 截面去极值 / 标准化 / 正交化 / 加权合成
├── docs/
│   ├── CHANGELOG.md                     # 变更记录
│   ├── RELEASE_v1.0.0.md                # 本次发布说明（可直接作 Release 正文）
│   ├── PUBLISHING.md                    # 维护者发布手册
│   └── CNE5-描述变量与开源接口映射.md   # 接口映射与实测验证记录
├── reference/upstream/    # 原仓库源码快照，仅供对照
├── cache/                 # 本地缓存（日线、财务、元数据），可随时删
└── outputs/               # 因子收益、净值、统计、图、sqlite 库
```

## 2. 能分析什么（先看这个）

| 分析对象 | 你给的输入 | 命令 | 得到什么 | 依赖 |
| --- | --- | --- | --- | --- |
| **一只股票** | 6 位代码 | `python check_single.py 600519` | 22 个描述变量原值 + TTM + 股本口径交叉校验 | 无需建库 |
| **一批股票（股票池）** | 池名 `csi300`/`csi500`/`csi1000`/`all` | `builddb.py` → `Barra_Model.py` | 10 个风格因子的纯因子收益、累计净值、t 值/IR | 无 |
| **自选股票组合** | 代码 + 权重 CSV | `portfolio_analysis.py --holdings w.csv --date 2026-12-18` | 组合 10 个风格暴露、行业权重、与池内均值对比 | 需先建库 |
| **基金（看季报持仓）** | 基金代码 | `portfolio_analysis.py --fund 110022 --date 2025-03-31` | 同上，持仓自动从季报拉 | 需先建库 |
| **基金/组合/指数（只有净值）** | 基金代码或净值 CSV | `fund_analysis.py --code 110020` | 隐含风格暴露、市场 β、R²、静态归因、风格漂移 | 需先跑 `Barra_Model` |

**执行顺序**（箭头后面依赖前面的产物）：

```
check_single.py          独立，随时可跑
      ↓
builddb.py          →  outputs/db/AllData_*.sqlite      ← portfolio_analysis.py 读这个
      ↓
Barra_Model.py      →  outputs/factor_returns.csv       ← fund_analysis.py 读这个
```

### 2.1 环境

```bash
git clone https://github.com/sheenhero/barra-cne5.git && cd barra-cne5
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2.2 单只股票：看变量，不看「好坏」

```bash
python check_single.py 600519
python check_single.py 600887 --dates 2026-06-30 2026-12-25
```

输出 22 个描述变量的原始数值 + 财报口径 + 总市值校验。
**这只股票「好不好」它不回答**——z-score 必须有横截面才有意义。要看相对位置，
用 `portfolio_analysis.py` 输出里的「相对池内」那一列。

### 2.3 股票池：解因子收益

```bash
python builddb.py --pool csi300 --start 2025-01-01 --freq W
python Barra_Model.py
python Barra_Model.py --score          # 额外输出纯因子暴露矩阵自检
```

首次约 5–8 分钟（600 次日线请求 + 300 次财务请求），之后走缓存约 3 分钟。

### 2.4 自选组合 / 基金持仓：算组合暴露

组合 CSV 只要两列，列名不敏感：

```csv
股票代码,权重
600519,20
600036,20
000858,15
```

```bash
python portfolio_analysis.py --holdings demo_holdings.csv --date 2026-12-18 --name 我的组合
python portfolio_analysis.py --fund 110022 --date 2025-03-31
```

输出组合的 10 个风格暴露、行业权重、以及与股票池均值的对比。库外标的（不在当前股票池里）
会被剔除并报覆盖率，权重在覆盖部分内重新归一。细节见第 10 节。

### 2.5 只有净值：反推隐含暴露

```bash
python fund_analysis.py --code 110020
python fund_analysis.py --nav my_nav.csv --name 我的组合
```

净值 CSV 只要一列日期 + 一列数值。细节见第 9 节。

## 3. 数据源映射

| 数据 | 免费接口 | 替代了什么 |
| --- | --- | --- |
| 个股日线（前复权 / 不复权） | `ak.stock_zh_a_hist_sina(symbol, adjust='qfq'/''）` | `get_price(fq='post')` |
| 基准指数 | `ak.index_zh_daily_sina('sh000300')` | `get_price` |
| 股票池 | `ak.index_stock_cons_csindex` / `ak.stock_info_a_code_name` | `get_index_stocks` |
| 行业分类 | `ak.index_first_info_sw` + `ak.index_component_sw` | `get_industry` |
| 财务科目 | `ak.stock_financial_abstract` | `get_fundamentals` |
| 总市值 | 腾讯 `qt.gtimg.cn` 批量（f[44] 流通 / f[45] 总） | 平台市值字段 |
| 盈利预测 EPS | `ak.stock_profit_forecast_em()` 一次覆盖 2765 只 | 一致预期 |
| 风格因子暴露 | **本项目自算** | `get_factor_values` ← 最大区别 |

全部接口在本机实测通过（akshare 1.20.78），实测记录见 `docs/CNE5-描述变量与开源接口映射.md`。

## 4. 22 个描述变量怎么来的

| 风格因子 | 描述变量 | 实现要点 |
| --- | --- | --- |
| Beta | BETA / HALPHA / HSIGMA | 2 年周收益对沪深300 一次 WLS 回归，同时产出三个变量；残差波动年化 |
| Momentum | RSTR | T−21 到 T−273 的对数收益（剔除最近一个月） |
| Size | LNSIZE | `ln(不复权收盘 × 流通股本 × 总市值/流通市值)` |
| Residual Volatility | DASTD / CMRA | 252 日对数收益标准差年化 / 252 日对数价格极差 |
| Non-linear Size | NLSIZE | 截面：z³ 对 z 正交化取残差（在 `style_factors.py` 里做） |
| Book-to-Price | BTOP | 股东权益合计 / 当日总市值 |
| Liquidity | STOM / STOQ / STOA | 21 / 63 / 252 日均换手率（新浪 `turnover` 列，已是小数） |
| Earnings Yield | EPIBS / ETOP / CETOP | 预测 EPS/价格；归母净利 TTM/市值；经营现金流 TTM/市值 |
| Growth | SGRO / EGRO / EGRSF / EGRLF | 5 年营收与净利 CAGR；1 年预测增长；远端预测 CAGR（降级实现） |
| Leverage | MLEV / DTOA / BLEV | (市值+总负债)/市值；资产负债率；1/(1−资产负债率) |

## 5. 相对原版的关键改动

**必须改的**

1. 因子暴露不再由平台给，改为本地计算 22 个描述变量再合成 10 个风格因子。
2. 一次日线请求拿不到「复权价 + 原始价」，所以每只股票拉**两次**：
   收益率类用 `qfq`，市值用不复权价 × 总股本。混用会把历史市值算错。
3. 财务数据加了 **point-in-time 对齐**：按法定披露截止日（一季报 4/30、半年报 8/31、
   三季报 10/31、年报次年 4/30）选择当时已披露的报告期，避免用到未来财报。
4. `sw_l1.csv` 从 2014 版 28 个行业重新生成为 2021 版 31 个。

**修掉的 bug（原版存在但没暴露）**

1. `barra_function.py` 里行业约束矩阵 `R2[0,(1+Q):]` 的宽度与 `R` 的列数不匹配，
   行业数变化时报 `could not broadcast`；已改为按 `Q`、`P` 显式定位自由参数槽位。
2. `np.matrix` 在 numpy 2.x 已弃用，改为 `ndarray`；病态矩阵退回伪逆。
3. 周收益重采样会为「未走完的当周」生成未来日期标签（数据到 12-28 却出现 2027-01-01），
   那是 1 天数据算出的假周收益，会污染 beta 回归——已剔除。
4. `CMRA` 原写成「log 价格累加和」的极差，量纲不对；改为对数价格（即累计对数收益）的极差。
5. 行业哑变量全为 0 时约束矩阵奇异，现在按截面上真实有成分股的行业动态构造。

## 6. 口径与偏差（必须知道）

| 项 | 处理 | 偏差 |
| --- | --- | --- |
| EGRLF | 无开源长期一致预期，用「当前财年→最远可得年度」的年化 CAGR 替代 | 与真正长期预期有偏差，Growth 因子解释力偏弱 |
| BTOP | 用「股东权益合计」（含少数股东权益），免费源无「普通股账面值」 | 略偏高 |
| MLEV / BLEV | 用总负债替代「长期负债+优先股」，A 股几乎无优先股 | 与 Barra 原定义有差，业界常见近似 |
| DTOA | 直接用「资产负债率」字段 | 无 |
| 行业分类 | 只有**当前**申万成分，无法回溯历史行业归属 | 回测存在行业漂移 |
| 股票池 | 用当前指数成分回溯 | 生存者偏差，**实测两年区间池内个股收益中位数 +13.2%，真实沪深300 仅 +5.7%** |
| 盈利预测 | `stock_profit_forecast_em` 只有当前快照，回测历史日期用它有**前视偏差** | 见 `config.FORECAST_LOOKAHEAD`，可关 |
| 风格因子合成权重 | Barra 未公开精确权重，`config.FACTOR_WEIGHTS` 是研报常见近似值 | 可设 `USE_EQUAL_WEIGHT=True` 改等权 |

**权益乘数与净资产口径不一致**：实测茅台 2026Q3 的「净资产 × 权益乘数」= 3382 亿，
「净资产 /(1−资产负债率)」= 3183 亿，差 6.3%。原因是权益乘数用归母权益、净资产含少数股东权益。
本实现统一以**资产负债率**为准反推总资产 / 总负债。

## 7. 产出

`outputs/` 下：

- `descriptors.parquet`：22 个描述变量长表（date × code）
- `descriptor_coverage.csv`：各描述变量覆盖率，用来判断哪些变量数据不足
- `db/AllData_*.sqlite`：主库，每个交易日一张表（行业、收益、市值、10 个风格因子）
- `factor_returns.csv`：全部因子（含行业）逐期纯因子收益
- `style_factors_cum.csv` / `style_factor_return.png`：10 个风格因子累计净值
- `style_factor_stats.csv`：年化收益、波动、t 值、IR
- `pure_factor_exposure.csv`（`--score`）：纯因子暴露矩阵自检
- `fund/<名称>/`：`exposure.csv`、`rolling_exposure.csv`、`attribution.csv`、`fund_style.png`
- `portfolio/<名称>/`：`exposure.csv`、`industry_weight.csv`、`weights_used.csv`、`portfolio_exposure.png`

## 8. 已验证

- 单只股票 22 个描述变量全部产出（`check_single.py 600519`），数值与公开口径一致：
  BTOP 14.7%、ETOP 4.3%、CETOP 5.6%、BLEV 1.135、DTOA 11.9%、SGRO 11.9%
- 沪深300 × 2025-01 ~ 2026-12 × 周频，299 只 / 103 个截面跑通
- 纯因子暴露矩阵：风格块精确等于单位阵（最大偏离 0.0），行业块对角 0.94~0.99、
  行和严格为 0，与原仓库 `纯因子组合因子暴露矩阵.csv` 结构一致
- 约束校验：Σ(市值权重 × 行业因子收益) = 0（数值误差 1e-8 量级）
- 指数基金归因标定：110020（沪深300ETF联接）R² = 0.9985、市场 β = 0.95 (t = 208)、
  风格暴露全 ≈ 0，工具行为符合预期

## 9. 基金 / 组合分析（净值法）

Barra 截面模型吃的是「几百只股票 × 同一日期」的横截面，**一只基金的净值只有时间维度，
不能直接喂进去**。但换个位置就行：模型解出的 10 个风格因子收益是纯因子组合的收益率序列，
把基金净值收益对它回归，系数就是基金的风格暴露（Sharpe 收益法归因）。

```
r_fund,t = α + β_mkt·market_t + Σ_k β_k·f_k,t + ε_t
```

```bash
python fund_analysis.py --code 110020                      # 按基金代码自动拉净值
python fund_analysis.py --nav my_fund.csv --name 我的组合   # 自带净值文件
python fund_analysis.py --code 110022 --window 26 --start 2025-06-01
```

净值文件只要含一个日期列 + 一个数值列，列名不敏感（自动识别）。

**实测校准**

| 标的 | 类型 | R² | 市场 β | 残差波动 | 判断 |
| --- | --- | --- | --- | --- | --- |
| 110020 易方达沪深300ETF联接A | 指数基金 | 0.9985 | 0.95 (t=208) | 0.46% | 风格暴露全≈0，符合指数基金特征 ✓ |
| 110022 易方达消费行业 | 主动消费 | 0.25 | 0.26 | 12.2% | 2025–2026 消费与大盘脱钩（日频相关性 0.84→0.40），特异收益占主导 |

指数基金那一行是工具正确性的标定：市场 β 应≈1、风格暴露应≈0、R² 应接近 1，实测全部吻合。

> 注意：这里的 `market` 用的是**真实沪深300 指数收益**，不是回归解出的 `cfactor`。
> `cfactor` 是市值加权组合的收益，含生存者偏差，直接用来回归会污染 β。

## 10. 组合 / 基金分析（持仓法）

净值法只能反推出 10 个风格 + 市场 β，**拆不到行业和个股**。持仓法直接算：

```
组合暴露_k = Σ_i ( w_i × 个股 i 的风格暴露_k )
```

```bash
python portfolio_analysis.py --holdings demo_holdings.csv --date 2026-12-18 --name 我的组合
python portfolio_analysis.py --fund 110022 --date 2025-03-31
```

- `--holdings`：CSV，两列（代码 + 权重），列名不敏感，权重可以是百分数或小数
- `--fund`：基金代码，自动从 `ak.fund_portfolio_hold_em` 拉最近季报持仓
- `--date`：取**不晚于**该日的最近一个截面（所以给 2027-01-01 也能拿到最新一期）
- 库外标的会被剔除并报覆盖率，权重在覆盖部分内重新归一

`--date` 应给**季报披露日之后**的日期。2025Q1 持仓要给 2025-06-30 及以后，
给 2025-03-31 会用到当时还没公布的截面（前视偏差）。

**实测**

| 标的 | 覆盖 | 说明 |
| --- | --- | --- |
| 基金 110022 @ 2025-03-31 | 76.7% | 16 只重仓股里只有 9 只在沪深300 池内，其余在池外被剔除 |
| `demo_holdings.csv`（6 只） | 100% | 全在沪深300 内 |

覆盖率低是**股票池太窄**导致的，不是代码问题。想覆盖 95% 以上就跑全市场池：

```bash
python builddb.py --pool all        # 约 20 分钟，5000+ 只
```

**两条路径怎么选**

| | 净值法（`fund_analysis.py`） | 持仓法（`portfolio_analysis.py`） |
| --- | --- | --- |
| 输入 | 净值序列 | 持仓明细 |
| 输出 | 回归出的隐含暴露，只有 10 个风格 + 市场 | Σ(权重 × 个股暴露)，可拆到行业 / 个股 |
| 时间维度 | 全样本 + 滚动窗口，能看**风格漂移** | 单期快照，看当期持仓特征 |
| 适用 | 只拿得到净值；或想看基金历史风格变化 | 拿得到季报持仓，且要精确到行业和个股 |
| 精度 | 受共线性影响，风格之间可能互相抵消 | 加总口径，精确（前提是持仓完整） |

两个一起用最有意义：净值法看「基金这些年风格怎么变的」，持仓法看「上个季度它到底拿着什么」。

## 11. 许可与致谢

本项目以 MIT 许可发布，见 `LICENSE`。

模型结构、纯因子组合求解思路来自 [jackylwj/Barra_factor_model](https://github.com/jackylwj/Barra_factor_model)；
描述变量定义参考 Barra CNE5 官方文档及公开研报；数据来自 akshare（新浪财经、东方财富）与腾讯行情公开接口。

**仅供研究学习，不构成投资建议。** 免费接口有频率限制，请勿高频抓取。
