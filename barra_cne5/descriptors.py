"""22 个描述变量（Descriptor）计算。

对照《CNE5-描述变量与开源接口映射.md》第 2、3 节逐条落地。
时间序列部分用不复权/前复权双轨数据，截面部分留给 style_factors。

产出长表：index=(date, code6)，columns=22 个描述变量。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from . import fundamentals as F
from .prices import weekly_returns
from .utils import LOG

DESCRIPTORS = [
    "BETA", "HALPHA", "HSIGMA",                    # beta 家族，同一次回归
    "RSTR", "DASTD", "CMRA", "LNSIZE",
    "STOM", "STOQ", "STOA",
    "BTOP", "ETOP", "CETOP",
    "EPIBS", "EGRSF", "EGRLF", "SGRO", "EGRO",
    "MLEV", "DTOA", "BLEV",
    "NLSIZE",                                      # 由截面计算，见 style_factors
]


# ---------------------------------------------------------------- 回归

def _ols_beta_family(r_i: np.ndarray, r_m: np.ndarray) -> dict:
    """r_i = α + β·r_m + ε  →  BETA / HALPHA / HSIGMA 一次产出。"""
    n = len(r_i)
    if n < config.BETA_MIN_OBS:
        return {"BETA": np.nan, "HALPHA": np.nan, "HSIGMA": np.nan}
    X = np.column_stack([np.ones(n), r_m])
    coef, *_ = np.linalg.lstsq(X, r_i, rcond=None)
    resid = r_i - X @ coef
    sigma = resid.std(ddof=1) * np.sqrt(52)        # 周频 → 年化
    return {"BETA": float(coef[1]), "HALPHA": float(coef[0]), "HSIGMA": float(sigma)}


# ---------------------------------------------------------------- 财务派生

def _financial_descriptors(fin: pd.DataFrame, period: str, mcap: float,
                           fc: pd.DataFrame | None, price: float,
                           date: pd.Timestamp) -> dict:
    """给定报告期与当期市值，算 BTOP/ETOP/CETOP/MLEV/DTOA/BLEV/SGRO/EGRO。"""
    out = {k: np.nan for k in
           ["BTOP", "ETOP", "CETOP", "MLEV", "DTOA", "BLEV", "SGRO", "EGRO"]}
    if fin is None or fin.empty or period is None:
        return out

    def val(col):
        return float(fin.at[period, col]) if col in fin.columns and period in fin.index \
            else np.nan

    equity = val("equity")
    dr_pct = val("debt_ratio")

    # 资产负债率直接就是 DTOA，且是最可靠的口径（实测「权益乘数」与净资产互相矛盾，
    # 见 README「口径校验」一节），所以统一用 debt_ratio 反推总负债/总资产
    if pd.notna(dr_pct) and 0 <= dr_pct < 100:
        dr = dr_pct / 100.0
        if pd.notna(equity):
            total_asset = equity / (1 - dr)
            total_debt = total_asset - equity
            out["DTOA"] = dr
            out["BLEV"] = (equity + total_debt) / equity if equity != 0 else np.nan
            if pd.notna(mcap) and mcap > 0:
                out["MLEV"] = (mcap + total_debt) / mcap
            out["BTOP"] = equity / mcap if (pd.notna(mcap) and mcap > 0) else np.nan
    elif pd.notna(equity) and pd.notna(mcap) and mcap > 0:
        out["BTOP"] = equity / mcap

    # 盈利/现金流收益率用 TTM
    if pd.notna(mcap) and mcap > 0:
        ni_ttm = F.ttm_value(fin, "net_income", period)
        cfo_ttm = F.ttm_value(fin, "cfo", period)
        if pd.notna(ni_ttm):
            out["ETOP"] = ni_ttm / mcap
        if pd.notna(cfo_ttm):
            out["CETOP"] = cfo_ttm / mcap

    # 5 年 CAGR：只用年报，且是截至 date 已披露的年报
    annuals = sorted([p for p in fin.index
                      if str(p).endswith("1231")
                      and F.period_available_date(p) <= date])
    if len(annuals) >= 6:
        p1 = annuals[-1]
        p0 = f"{int(p1[:4]) - 5}1231"
        if p0 in fin.index:
            for col, key in (("revenue", "SGRO"), ("net_income", "EGRO")):
                if col not in fin.columns:
                    continue
                v1, v0 = fin.at[p1, col], fin.at[p0, col]
                # 基期为负时 CAGR 无意义，直接给 NaN 交给截面去极值
                if pd.notna(v1) and pd.notna(v0) and v0 > 0 and v1 > 0:
                    out[key] = (v1 / v0) ** (1 / 5) - 1
    return out


def _forecast_descriptors(fc: pd.DataFrame | None, price: float,
                          date: pd.Timestamp) -> dict:
    """EPIBS / EGRSF / EGRLF。fc 为 code 的 (year, eps) 小表。"""
    out = {"EPIBS": np.nan, "EGRSF": np.nan, "EGRLF": np.nan}
    if fc is None or fc.empty or not pd.notna(price) or price <= 0:
        return out

    eps = fc.set_index("year")["eps"].sort_index()
    years = list(eps.index)
    fy1 = next((y for y in years if y >= date.year), years[-1])
    if fy1 not in eps.index or not pd.notna(eps.get(fy1)):
        return out

    out["EPIBS"] = float(eps[fy1]) / price

    fy2 = fy1 + 1
    if fy2 in eps.index and pd.notna(eps.get(fy2)) and eps[fy1] != 0:
        out["EGRSF"] = float(eps[fy2]) / float(eps[fy1]) - 1

    # EGRLF 降级方案：开源拿不到分析师长期增速一致预期，
    # 用「远端预测 CAGR」替代 —— 从当前财年算到最远可得年度的年化复合增速。
    # 与真正的长期一致预期有偏差，因子文档中需显式标注。
    far = [y for y in years if y > fy1 and pd.notna(eps.get(y)) and eps[y] > 0]
    if far and eps[fy1] > 0:
        y_end = max(far)
        out["EGRLF"] = (float(eps[y_end]) / float(eps[fy1])) ** (1.0 / (y_end - fy1)) - 1
    return out


# ---------------------------------------------------------------- 单只股票

def compute_stock(code6: str, df: pd.DataFrame, dates: list[pd.Timestamp],
                  fin: pd.DataFrame | None, k_share: float,
                  bench_wk: pd.Series, fc: pd.DataFrame | None,
                  use_forecast: bool) -> pd.DataFrame:
    """算单只股票在给定日期上的全部描述变量。"""
    df = df.sort_index()
    idx = df.index
    close_adj = df["close_adj"].astype(float)
    close_raw = df["close_raw"].astype(float)
    shares = df["outstanding_share"].astype(float)

    logp = np.log(close_adj.replace(0, np.nan))
    ret = logp.diff()

    # 波动 / 极差 / 相对强度 / 流动性：一次性滚动算完，再按日期取
    dastd = ret.rolling(config.VOL_WINDOW, min_periods=60).std(ddof=1) * np.sqrt(252)
    # CMRA：累计对数收益路径的极差（log 价格本身即累计对数收益，无需再 cumsum）
    cmra = (logp.rolling(config.VOL_WINDOW, min_periods=60).max()
            - logp.rolling(config.VOL_WINDOW, min_periods=60).min())
    to = df["turnover"].astype(float)
    stom = to.rolling(21, min_periods=10).mean()
    stoq = to.rolling(63, min_periods=30).mean()
    stoa = to.rolling(252, min_periods=120).mean()

    mcap = close_raw * shares * (k_share if pd.notna(k_share) else 1.0)
    lnsize = np.log(mcap.where(mcap > 0))

    # 周收益，用于 beta 回归
    stk_wk = weekly_returns(close_adj)
    joined = pd.concat([stk_wk.rename("ri"), bench_wk.rename("rm")],
                       axis=1, sort=True).dropna()

    dates_arr = np.array(idx.values, dtype="datetime64[ns]")
    rows = {}
    fund_cache: dict[str, dict] = {}

    for d in dates:
        d64 = np.datetime64(pd.Timestamp(d), "ns")
        pos = int(np.searchsorted(dates_arr, d64, side="right")) - 1
        if pos < 0:
            continue
        rec = {}
        rec["DASTD"] = dastd.iloc[pos]
        rec["CMRA"] = cmra.iloc[pos]
        rec["STOM"], rec["STOQ"], rec["STOA"] = stom.iloc[pos], stoq.iloc[pos], stoa.iloc[pos]
        rec["LNSIZE"] = lnsize.iloc[pos]

        p_lag = pos - config.MOM_LAG
        p_far = p_lag - config.MOM_WINDOW
        rec["RSTR"] = (logp.iloc[p_lag] - logp.iloc[p_far]) if p_far >= 0 else np.nan

        # beta 家族：截至 d 的最近 BETA_WEEKS 周
        if len(joined):
            k = int(np.searchsorted(joined.index.values, d64, side="right"))
            win = joined.iloc[max(0, k - config.BETA_WEEKS):k]
            rec.update(_ols_beta_family(win["ri"].values, win["rm"].values))
        else:
            rec.update({"BETA": np.nan, "HALPHA": np.nan, "HSIGMA": np.nan})

        # 财务派生：同一报告期只算一次
        if fin is not None and not fin.empty:
            period = F.asof_period(list(fin.index), pd.Timestamp(d))
            if period is not None and period not in fund_cache:
                fund_cache[period] = _financial_descriptors(
                    fin, period, float(mcap.iloc[pos]) if pd.notna(mcap.iloc[pos]) else np.nan,
                    None, float(close_raw.iloc[pos]), pd.Timestamp(d))
            if period is not None:
                rec.update(fund_cache[period])
                # 市值随日变动，BTOP/MLEV/ETOP 需按当日市值重算比例
                mc = float(mcap.iloc[pos]) if pd.notna(mcap.iloc[pos]) else np.nan
                if period in fin.index and pd.notna(mc) and mc > 0:
                    eq = fin.at[period, "equity"] if "equity" in fin.columns else np.nan
                    if pd.notna(eq):
                        rec["BTOP"] = eq / mc
                        dr = fin.at[period, "debt_ratio"] if "debt_ratio" in fin.columns else np.nan
                        if pd.notna(dr) and 0 <= dr < 100:
                            debt = eq * (dr / 100) / (1 - dr / 100)
                            rec["MLEV"] = (mc + debt) / mc
                    nt = F.ttm_value(fin, "net_income", period)
                    ct = F.ttm_value(fin, "cfo", period)
                    if pd.notna(nt):
                        rec["ETOP"] = nt / mc
                    if pd.notna(ct):
                        rec["CETOP"] = ct / mc
        else:
            rec.update({"BTOP": np.nan, "ETOP": np.nan, "CETOP": np.nan,
                        "MLEV": np.nan, "DTOA": np.nan, "BLEV": np.nan,
                        "SGRO": np.nan, "EGRO": np.nan})

        n_fc = None
        if use_forecast and fc is not None and not fc.empty:
            n_fc = fc[fc["code6"] == code6]
        rec.update(_forecast_descriptors(n_fc, float(close_raw.iloc[pos]),
                                         pd.Timestamp(d)))
        rows[pd.Timestamp(d)] = rec

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "date"
    out["code6"] = code6
    return out


# ---------------------------------------------------------------- 批量

def build_descriptors(universe: pd.DataFrame, dates: list[pd.Timestamp],
                      prices: dict[str, pd.DataFrame],
                      fins: dict[str, pd.DataFrame],
                      quotes: pd.DataFrame,
                      forecast: pd.DataFrame | None,
                      use_forecast: bool | None = None) -> pd.DataFrame:
    """全池 × 全日期 的描述变量长表。"""
    if use_forecast is None:
        use_forecast = config.USE_FORECAST

    bench_daily = pd.read_parquet(config.META_CACHE / f"bench_{config.BENCHMARK}.parquet")["close"] \
        if (config.META_CACHE / f"bench_{config.BENCHMARK}.parquet").exists() else None
    if bench_daily is None:
        from .prices import load_benchmark_daily
        bench_daily = load_benchmark_daily()["close"]
    bench_wk = weekly_returns(bench_daily.astype(float))

    k_map = quotes.set_index("sina_symbol")["k_share"].to_dict() if not quotes.empty else {}

    parts = []
    bar = tqdm(total=len(universe), desc="计算描述变量", ncols=88)
    for _, row in universe.iterrows():
        sym, code6 = row["sina_symbol"], row["code6"]
        bar.update(1)
        df = prices.get(sym)
        if df is None or len(df) < config.MIN_PRICE_ROWS:
            continue
        try:
            one = compute_stock(code6, df, dates, fins.get(code6),
                                k_map.get(sym, np.nan), bench_wk, forecast, use_forecast)
        except Exception as e:                        # noqa: BLE001
            LOG.debug("%s 描述变量计算失败：%s", code6, e)
            continue
        if not one.empty:
            parts.append(one)
    bar.close()

    if not parts:
        raise RuntimeError("没有任何股票算出描述变量，检查数据源")

    desc = pd.concat(parts).reset_index().set_index(["date", "code6"]).sort_index()
    for c in DESCRIPTORS:
        if c not in desc.columns:
            desc[c] = np.nan
    LOG.info("描述变量完成：%d 个 (日期,股票) 观测，日期数 %d",
             len(desc), desc.index.get_level_values(0).nunique())
    return desc[DESCRIPTORS]
