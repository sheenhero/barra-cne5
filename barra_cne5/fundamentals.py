"""财务数据层：财务摘要宽表 + 腾讯总市值 + 盈利预测。

原仓库 get_factor_values 直接把 BTOP/ETOP/LEVERAGE 等算好给你；
免费源只给原始财务科目，所以这里要自己做三件事：
  1. 从 stock_financial_abstract 的 80×106 宽表里抽科目
  2. 按法定披露截止日做 point-in-time 对齐，避免用未来财报
  3. 用腾讯行情批量取总市值（总市值 = 不复权收盘价 × 总股本）
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import akshare as ak
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

import config
from .utils import LOG, chunked, polite_sleep, retry

# 宽表行名 → 内部字段名
METRIC_MAP = {
    "股东权益合计(净资产)": "equity",
    "营业总收入": "revenue",
    "归母净利润": "net_income",
    "经营现金流量净额": "cfo",
    "资产负债率": "debt_ratio",      # 单位：%
    "权益乘数": "equity_multiplier",
    "基本每股收益": "eps",
    "每股净资产": "bps",
}
METRIC_NAMES = list(METRIC_MAP)


# ---------------------------------------------------------------- 财务摘要

@retry()
def _fetch_abstract(code6: str) -> pd.DataFrame:
    return ak.stock_financial_abstract(symbol=code6)


def extract_metrics(fa: pd.DataFrame) -> pd.DataFrame:
    """宽表 → 指标矩阵（index=报告期字符串，columns=内部字段）。

    注意：宽表里「归母净利润」「营业总收入」「资产负债率」各出现两次
    （常用指标组 / 成长能力组 / 财务风险组），drop_duplicates 保留第一行即可，
    实测两组数值一致；「权益乘数」只在财务风险组出现，也能正常取到。
    """
    if fa is None or fa.empty:
        return pd.DataFrame()

    df = fa.drop_duplicates(subset=["指标"], keep="first")
    df = df[df["指标"].isin(METRIC_NAMES)]
    if df.empty:
        return pd.DataFrame()

    period_cols = [c for c in df.columns if str(c).isdigit() and len(str(c)) == 8]
    out = {}
    for _, row in df.iterrows():
        vals = pd.to_numeric(
            pd.Series([row[c] for c in period_cols]), errors="coerce")
        out[METRIC_MAP[row["指标"]]] = vals.values
    res = pd.DataFrame(out, index=pd.Index(period_cols, name="period"))
    res = res.sort_index()
    # 资产负债率 / 权益乘数 单位是百分数/倍数，原始即为数值，无需换算
    return res


class FinancialStore:
    """一只股票一个 parquet，财务表按季更新，缓存久一点（默认与日线同 TTL）。"""

    def __init__(self, cache_dir=None, workers: int | None = None):
        self.dir = cache_dir or config.FIN_CACHE
        self.dir.mkdir(parents=True, exist_ok=True)
        self.workers = workers or max(2, config.MAX_WORKERS // 2)

    def path(self, code6: str):
        return self.dir / f"{code6}.parquet"

    def load(self, code6: str, refresh: bool = False) -> pd.DataFrame | None:
        p = self.path(code6)
        if p.exists() and not refresh:
            if (time.time() - p.stat().st_mtime) / 3600 < config.CACHE_TTL_HOURS:
                try:
                    return pd.read_parquet(p)
                except Exception:                     # noqa: BLE001
                    p.unlink(missing_ok=True)
        try:
            fa = _fetch_abstract(code6)
            polite_sleep()
            m = extract_metrics(fa)
            if m.empty:
                raise ValueError("无可用指标")
            m.to_parquet(p)
            return m
        except Exception as e:                        # noqa: BLE001
            if p.exists():
                LOG.debug("%s 财务刷新失败，退回旧缓存：%s", code6, e)
                return pd.read_parquet(p)
            LOG.warning("%s 财务拉取失败：%s", code6, e)
            return None

    def load_many(self, codes: list[str], refresh: bool = False) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        todo = []
        for c in codes:
            p = self.path(c)
            if p.exists() and not refresh:
                age_h = (time.time() - p.stat().st_mtime) / 3600
                if age_h < config.CACHE_TTL_HOURS:
                    try:
                        out[c] = pd.read_parquet(p)
                        continue
                    except Exception:                 # noqa: BLE001
                        pass
            todo.append(c)

        if todo:
            LOG.info("拉取 %d 只财务摘要（缓存命中 %d 只）", len(todo), len(out))
            bar = tqdm(total=len(todo), desc="下载财务", ncols=88)
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                futs = {ex.submit(self.load, c, refresh): c for c in todo}
                for f in as_completed(futs):
                    c = futs[f]
                    try:
                        df = f.result()
                    except Exception:                 # noqa: BLE001
                        df = None
                    if df is not None and not df.empty:
                        out[c] = df
                    bar.update(1)
            bar.close()
        LOG.info("财务就绪：%d / %d 只", len(out), len(codes))
        return out


# ---------------------------------------------------------------- Point-in-time

def period_available_date(period: str) -> pd.Timestamp:
    """报告期 → 法定披露截止日。"""
    period = str(period)
    year, mmdd = int(period[:4]), period[4:]
    lag_y, month, day = config.DISCLOSURE_LAG.get(mmdd, (0, 12, 31))
    return pd.Timestamp(year=year + lag_y, month=month, day=day)


def asof_period(periods: list[str], date: pd.Timestamp) -> str | None:
    """截至 date 已披露的最近一期报告。"""
    avail = [p for p in periods if period_available_date(p) <= date]
    return max(avail) if avail else None


def _prev_year(period: str) -> str:
    return f"{int(period[:4]) - 1}{period[4:]}"


def ttm_value(fin: pd.DataFrame, col: str, period: str) -> float:
    """TTM = 本期累计 + 上年年报 − 上年同期累计。"""
    if col not in fin.columns:
        return np.nan
    v_now = fin.at[period, col] if period in fin.index else np.nan
    if str(period).endswith("1231"):
        return float(v_now) if pd.notna(v_now) else np.nan
    p_annual = f"{int(period[:4]) - 1}1231"
    p_prev = _prev_year(period)
    if p_annual in fin.index and p_prev in fin.index:
        a = fin.at[p_annual, col]
        b = fin.at[p_prev, col]
        if pd.notna(a) and pd.notna(b):
            return float(v_now + a - b)
    return np.nan


# ---------------------------------------------------------------- 腾讯总市值

@retry()
def _tx_quotes(symbols: list[str]) -> str:
    url = "http://qt.gtimg.cn/q=" + ",".join(symbols)
    r = requests.get(url, timeout=config.REQUEST_TIMEOUT)
    r.encoding = "gbk"
    return r.text


def get_quotes(symbols: list[str], batch: int = 50) -> pd.DataFrame:
    """腾讯行情批量快照：现价 / 流通市值 / 总市值（亿元）。

    字段位置（原始 `~` split，88 个字段）：
        f[1] 名称  f[3] 现价  f[44] 流通市值  f[45] 总市值
    k = 总市值 / 流通市值 = 总股本 / 流通股本
    用来把 sina 的 outstanding_share（流通股本）放大回总股本。
    """
    rows = []
    for grp in chunked(list(symbols), batch):
        try:
            text = _tx_quotes(list(grp))
        except Exception as e:                        # noqa: BLE001
            LOG.warning("腾讯行情批次失败：%s", e)
            continue
        for line in text.strip().split(";"):
            if "~" not in line:
                continue
            f = line.split("~")
            if len(f) < 46:
                continue
            sym = line.split("=")[0].replace("v_", "").strip()
            try:
                price = float(f[3])
                float_cap = float(f[44] or 0)
                total_cap = float(f[45] or 0)
            except (ValueError, IndexError):
                continue
            rows.append({
                "sina_symbol": sym,
                "name": f[1],
                "price": price,
                "float_mcap": float_cap,
                "total_mcap": total_cap,
                "k_share": (total_cap / float_cap) if float_cap > 0 else np.nan,
            })
        polite_sleep()

    df = pd.DataFrame(rows)
    if df.empty:
        LOG.warning("腾讯行情未取到任何数据")
    return df


def get_market_cap_snapshot(symbols: list[str], refresh: bool = False) -> pd.DataFrame:
    p = config.META_CACHE / "quotes_tencent.parquet"
    if p.exists() and not refresh:
        if (time.time() - p.stat().st_mtime) / 3600 < 1.0:
            return pd.read_parquet(p)
    df = get_quotes(symbols)
    if not df.empty:
        df.to_parquet(p, index=False)
    return df


# ---------------------------------------------------------------- 盈利预测

FORECAST_COLS = ["2025预测每股收益", "2026预测每股收益", "2027预测每股收益", "2028预测每股收益"]


@retry()
def _fetch_forecast() -> pd.DataFrame:
    return ak.stock_profit_forecast_em()


def get_forecast(refresh: bool = False, ttl_hours: float = 12.0) -> pd.DataFrame:
    """东财一致预期，一次覆盖全市场 2765 只。列：code6 + 各年度预测 EPS。"""
    p = config.META_CACHE / "forecast_em.parquet"
    if p.exists() and not refresh:
        if (time.time() - p.stat().st_mtime) / 3600 < ttl_hours:
            df = pd.read_parquet(p)
            df["code6"] = df["code6"].astype(str).str.zfill(6)
            return df

    raw = _fetch_forecast()
    raw["code6"] = raw["代码"].astype(str).str.zfill(6)
    keep = ["code6", "名称", "研报数"] + [c for c in FORECAST_COLS if c in raw.columns]
    out = raw[keep].copy()
    for c in FORECAST_COLS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    # 长表化：code6 | 预测年度 | eps
    long = out.melt(id_vars=["code6", "名称"],
                    value_vars=[c for c in FORECAST_COLS if c in out.columns],
                    var_name="col", value_name="eps")
    long["year"] = long["col"].str.extract(r"(\d{4})").astype(int)
    long = long.dropna(subset=["eps"])[["code6", "year", "eps"]]
    long.to_parquet(p, index=False)
    LOG.info("盈利预测就绪：%d 条 / %d 只", len(long), long["code6"].nunique())
    return long
