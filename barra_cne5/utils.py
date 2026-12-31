"""通用工具：日志、重试、去极值、标准化、交易日历。"""

from __future__ import annotations

import logging
import random
import sys
import time
from functools import wraps
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

import config

_LOGGERS: dict[str, logging.Logger] = {}


def setup_logger(name: str = "barra", level: int = logging.INFO) -> logging.Logger:
    if name in _LOGGERS:
        return _LOGGERS[name]
    lg = logging.getLogger(name)
    lg.setLevel(level)
    lg.propagate = False
    if not lg.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)-7s %(message)s", "%H:%M:%S"))
        lg.addHandler(h)
    _LOGGERS[name] = lg
    return lg


LOG = setup_logger()


def retry(times: int | None = None, backoff: float | None = None,
          exceptions: tuple = (Exception,)):
    """指数退避重试。默认读取 config。"""
    times = times or config.RETRY_TIMES
    backoff = backoff or config.RETRY_BACKOFF

    def deco(fn: Callable):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last = None
            for i in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:          # noqa: PERF203
                    last = e
                    if i == times - 1:
                        break
                    time.sleep(backoff ** i + random.random() * 0.3)
            raise last  # type: ignore[misc]
        return wrapper
    return deco


def polite_sleep() -> None:
    lo, hi = config.REQUEST_SLEEP
    time.sleep(random.uniform(lo, hi))


def chunked(seq: Sequence, n: int) -> Iterable[Sequence]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# ---------------------------------------------------------------- 截面处理

def winsorize_mad(s: pd.Series, n: float | None = None) -> pd.Series:
    """MAD 去极值：clip 到 median ± n * 1.4826 * MAD。"""
    n = config.WINSOR_MAD if n is None else n
    x = s.astype(float)
    med = x.median()
    mad = (x - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return x
    scale = 1.4826 * mad
    return x.clip(med - n * scale, med + n * scale)


def zscore(s: pd.Series) -> pd.Series:
    """截面 z-score；标准差为 0 时返回全 0。"""
    x = s.astype(float)
    mu = x.mean()
    sd = x.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(0.0, index=x.index)
    return (x - mu) / sd


def fill_to_neutral(s: pd.Series) -> pd.Series:
    """标准化后的缺失暴露填 0（截面中性）。"""
    return s.fillna(0.0)


# ---------------------------------------------------------------- 交易日历

_CAL_CACHE: list[pd.DatetimeIndex] = []


def trading_calendar(start: str | None = None, end: str | None = None,
                     refresh: bool = False) -> pd.DatetimeIndex:
    """交易日历：取基准指数日线日期，落盘缓存一天。"""
    import akshare as ak

    path = config.META_CACHE / f"calendar_{config.BENCHMARK}.parquet"
    cal: pd.DatetimeIndex | None = None

    if path.exists() and not refresh:
        try:
            df = pd.read_parquet(path)
            if (time.time() - path.stat().st_mtime) < config.CACHE_TTL_HOURS * 3600:
                cal = pd.DatetimeIndex(pd.to_datetime(df["date"]))
        except Exception:  # noqa: BLE001
            cal = None

    if cal is None:
        idx = ak.index_zh_daily_sina(symbol=config.BENCHMARK)
        idx["date"] = pd.to_datetime(idx["date"])
        cal = pd.DatetimeIndex(idx["date"].sort_values().unique())
        pd.DataFrame({"date": cal}).to_parquet(path, index=False)

    if start:
        cal = cal[cal >= pd.Timestamp(start)]
    if end:
        cal = cal[cal <= pd.Timestamp(end)]
    return cal


def rebalance_dates(start: str, end: str, freq: str = "W") -> pd.DatetimeIndex:
    """在交易日历上按频率取再平衡日（取每个周期的最后一个交易日）。"""
    cal = trading_calendar(start, end)
    if len(cal) == 0:
        return cal
    freq = freq.upper()
    if freq == "D":
        return cal
    if freq == "W":
        key = cal.to_period("W")
    elif freq == "M":
        key = cal.to_period("M")
    else:
        raise ValueError(f"不支持的频率: {freq}")
    s = pd.Series(cal, index=key)
    return pd.DatetimeIndex(s.groupby(level=0).max().values)
