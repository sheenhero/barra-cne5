"""个股日线（新浪，支持前复权/不复权）与基准指数。

原仓库用 jqdatasdk.get_price 一次拿全市场；免费源只能逐只拉，
所以这里加了 parquet 缓存 + 并发 + 限速 + 增量。

关键点（见《CNE5-描述变量与开源接口映射.md》）：
  * 收益率类描述变量必须用前复权价，否则除权日会造出虚假大跌
  * 市值必须用「不复权收盘价 × 总股本」，用前复权价会把历史市值算错
    → 因此每只股票取两次：一次 adjust='' 拿原始价，一次 adjust='qfq' 拿复权价
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import akshare as ak
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from .utils import LOG, polite_sleep, retry

_STD_COLS = ["open_adj", "close_adj", "close_raw", "turnover", "amount", "outstanding_share"]


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    for c in ("open", "close", "turnover", "amount", "outstanding_share"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["close"]).sort_values("date").drop_duplicates("date")
    return out


@retry()
def _sina_hist(symbol: str, adjust: str) -> pd.DataFrame:
    return ak.stock_zh_a_hist_sina(symbol=symbol, adjust=adjust)


def fetch_stock(symbol: str) -> pd.DataFrame:
    """拉取单只股票的双轨日线，返回 date 索引的 DataFrame。"""
    raw = _norm(_sina_hist(symbol, ""))
    polite_sleep()
    adj = _norm(_sina_hist(symbol, "qfq"))
    polite_sleep()

    if raw.empty or adj.empty:
        raise ValueError("空数据")

    left = raw[["date", "close", "turnover", "amount", "outstanding_share"]] \
        .rename(columns={"close": "close_raw"})
    right = adj[["date", "open", "close"]].rename(
        columns={"open": "open_adj", "close": "close_adj"})

    df = pd.merge(left, right, on="date", how="inner")
    df = df.set_index("date").sort_index()[_STD_COLS]
    return df


def _trim(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    cut = df.index.max() - pd.Timedelta(days=config.PRICE_CACHE_DAYS)
    return df[df.index >= cut]


class PriceStore:
    """本地 parquet 缓存，一只股票一个文件。"""

    def __init__(self, cache_dir=None, workers: int | None = None):
        self.dir = cache_dir or config.PRICE_CACHE
        self.dir.mkdir(parents=True, exist_ok=True)
        self.workers = workers or config.MAX_WORKERS

    def path(self, symbol: str):
        return self.dir / f"{symbol}.parquet"

    # -------------------------------------------------- 单只
    def load(self, symbol: str, refresh: bool = False) -> pd.DataFrame | None:
        p = self.path(symbol)
        if p.exists() and not refresh:
            age_h = (time.time() - p.stat().st_mtime) / 3600
            if age_h < config.CACHE_TTL_HOURS:
                try:
                    return pd.read_parquet(p)
                except Exception:                     # noqa: BLE001
                    p.unlink(missing_ok=True)
        try:
            df = _trim(fetch_stock(symbol))
            if len(df) < config.MIN_PRICE_ROWS:
                raise ValueError(f"有效行数不足 {len(df)}")
            df.to_parquet(p)
            return df
        except Exception as e:                        # noqa: BLE001
            if p.exists() and not refresh:
                LOG.debug("%s 刷新失败，退回旧缓存：%s", symbol, e)
                return pd.read_parquet(p)
            LOG.warning("%s 拉取失败：%s", symbol, e)
            return None

    # -------------------------------------------------- 批量
    def load_many(self, symbols: list[str], refresh: bool = False,
                  show_progress: bool = True) -> dict[str, pd.DataFrame]:
        todo = [s for s in symbols if refresh or not self.path(s).exists()]
        cached = [s for s in symbols if s not in set(todo)]

        out: dict[str, pd.DataFrame] = {}
        for s in cached:                              # 先吃缓存
            try:
                out[s] = pd.read_parquet(self.path(s))
            except Exception:                         # noqa: BLE001
                todo.append(s)

        # 缓存文件存在但已过期的，同样要刷新
        stale = []
        for s in list(out):
            age_h = (time.time() - self.path(s).stat().st_mtime) / 3600
            if age_h >= config.CACHE_TTL_HOURS:
                stale.append(s)
        if not refresh:
            todo.extend(stale)

        if todo:
            LOG.info("需要拉取 %d 只（缓存命中 %d 只）", len(todo), len(out))
            bar = tqdm(total=len(todo), desc="下载日线", ncols=88)
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                futs = {ex.submit(self.load, s, refresh): s for s in todo}
                for f in as_completed(futs):
                    s = futs[f]
                    try:
                        df = f.result()
                    except Exception as e:            # noqa: BLE001
                        LOG.debug("%s 异常：%s", s, e)
                        df = None
                    if df is not None and len(df) >= config.MIN_PRICE_ROWS:
                        out[s] = df
                    bar.update(1)
            bar.close()

        LOG.info("日线就绪：%d / %d 只", len(out), len(symbols))
        return out


# ---------------------------------------------------------------- 基准

def load_benchmark_daily(symbol: str | None = None, refresh: bool = False) -> pd.DataFrame:
    symbol = symbol or config.BENCHMARK
    p = config.META_CACHE / f"bench_{symbol}.parquet"
    if p.exists() and not refresh:
        if (time.time() - p.stat().st_mtime) / 3600 < config.CACHE_TTL_HOURS:
            return pd.read_parquet(p)

    @retry()
    def _get():
        return ak.index_zh_daily_sina(symbol=symbol)

    df = _norm(_get())
    df = df.set_index("date")[["open", "close"]].sort_index()
    df.to_parquet(p)
    return df


def weekly_returns(close: pd.Series) -> pd.Series:
    """按 W-FRI 重采样成周收益（对数）。

    用 W-FRI 而不是自然周，避免跨周末错位（见文档 3.1）。
    注意：resample 会给「未走完的当周」一个未来日期标签（例如数据到 12-28 周一，
    却生成 2027-01-01 这个 bin），那是只用 1 天数据算出的假周收益，
    必须剔除，否则会污染 beta 回归。
    """
    s = close.astype(float).dropna()
    if s.empty:
        return pd.Series(dtype=float)
    wk = s.resample("W-FRI").last()
    wk = wk[wk.index <= s.index.max()]
    return np.log(wk).diff().dropna()
