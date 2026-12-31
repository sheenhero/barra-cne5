"""
Barra CNE5 —— 本地化配置（免费数据源版）

原仓库 jackylwj/Barra_factor_model 依赖 jqdatasdk（聚宽），因子暴露直接由平台给出。
本版把数据层整体替换为「akshare 新浪 + 腾讯行情」免费源，22 个描述变量全部自算。

所有可调参数集中在此文件，其余模块只读不写。
"""

from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
OUT_DIR = ROOT / "outputs"
DB_DIR = OUT_DIR / "db"
PRICE_CACHE = CACHE_DIR / "prices"
FIN_CACHE = CACHE_DIR / "financials"
META_CACHE = CACHE_DIR / "meta"

for _p in (CACHE_DIR, OUT_DIR, DB_DIR, PRICE_CACHE, FIN_CACHE, META_CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 回测区间
START_DATE = "2025-01-01"
END_DATE = None            # None = 最新交易日
REBALANCE_FREQ = "W"       # D 日频 / W 周频 / M 月频（建库日期粒度）
POOL = "csi300"            # csi300 / csi500 / csi1000 / all(全市场)
BENCHMARK = "sh000300"     # Beta 回归基准；要覆盖更早历史只能用沪深300

# ---------------------------------------------------------------- 网络
MAX_WORKERS = 6            # 新浪接口并发数，过高会触发限流
REQUEST_SLEEP = (0.03, 0.12)   # 每次请求后的随机休眠区间（秒）
RETRY_TIMES = 3
RETRY_BACKOFF = 1.8        # 退避倍数
REQUEST_TIMEOUT = 15

# ---------------------------------------------------------------- 缓存
PRICE_CACHE_DAYS = 1600    # 单只股票缓存保留的自然日数（约 4 年，够 2 年周频 Beta）
CACHE_TTL_HOURS = 20       # 缓存有效期，过期则重新拉取
MIN_PRICE_ROWS = 120       # 少于此行数的股票剔除（新股/长期停牌）

# ---------------------------------------------------------------- 财务时点
# 各报告期的法定披露截止日，用于 point-in-time 对齐，避免用到未来财报
DISCLOSURE_LAG = {
    "0331": (0, 4, 30),    # 一季报: 当年 4/30 前
    "0630": (0, 8, 31),    # 半年报: 当年 8/31 前
    "0930": (0, 10, 31),   # 三季报: 当年 10/31 前
    "1231": (1, 4, 30),    # 年报:   次年 4/30 前
}
USE_FORECAST = True        # 是否使用 stock_profit_forecast_em（EPIBS/EGRSF/EGRLF）
FORECAST_LOOKAHEAD = True  # 盈利预测只有当前快照，回测历史日期用它会引入前视偏差
                           # True  = 全区间都用（与原仓库一致，但存在前视）
                           # False = 仅最近 FORECAST_VALID_DAYS 天内的日期使用
FORECAST_VALID_DAYS = 10

# ---------------------------------------------------------------- 因子构建
STYLE_FACTORS = [
    "size", "beta", "momentum", "residual_volatility", "non_linear_size",
    "book_to_price_ratio", "liquidity", "earnings_yield", "growth", "leverage",
]

# 描述变量 → 风格因子 的合成权重
# 说明：Barra 官方未公开精确权重，以下为业界研报常见近似值。
# 若某描述变量当日缺失，权重会在剩余变量上重新归一化；全部缺失则该因子记 NaN。
FACTOR_WEIGHTS = {
    "size":                {"LNSIZE": 1.0},
    "beta":                {"BETA": 1.0},
    "momentum":            {"RSTR": 0.5, "HALPHA": 0.5},
    "residual_volatility": {"DASTD": 0.74, "CMRA": 0.16, "HSIGMA": 0.10},
    "non_linear_size":     {"NLSIZE": 1.0},
    "book_to_price_ratio": {"BTOP": 1.0},
    "liquidity":           {"STOM": 0.35, "STOQ": 0.35, "STOA": 0.30},
    "earnings_yield":      {"EPIBS": 0.68, "ETOP": 0.21, "CETOP": 0.11},
    "growth":              {"SGRO": 0.36, "EGRO": 0.36, "EGRSF": 0.14, "EGRLF": 0.14},
    "leverage":            {"MLEV": 0.38, "DTOA": 0.35, "BLEV": 0.27},
}
USE_EQUAL_WEIGHT = False   # True = 每个风格因子内部等权，忽略上面的权重

WINSOR_MAD = 5.0           # 去极值：中位数 ± N 倍 MAD
FILL_MISSING_EXPOSURE = True   # 标准化后缺失暴露填 0（截面中性），否则该股被剔除

# 描述变量窗口
BETA_WEEKS = 104           # 2 年周收益
BETA_MIN_OBS = 60
VOL_WINDOW = 252
MOM_LAG = 21
MOM_WINDOW = 252

# ---------------------------------------------------------------- 输出
WRITE_INTERMEDIATE_DB = True   # 是否额外落 factors/price/industry 三个中间库
DB_PREFIX = "AllData"
