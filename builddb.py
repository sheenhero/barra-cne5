"""
builddb.py —— 构建 Barra CNE5 回测数据库（本地化免费数据源版）

原版：builddb.py 调 jqdatasdk 的 get_factor_values / get_price / get_industry，
      因子暴露由聚宽平台直接给出。
本版：全部改为 akshare 新浪 + 腾讯行情，22 个描述变量与 10 个风格因子在本地算。

用法：
    python builddb.py                                  # 默认 config 里的参数
    python builddb.py --pool csi300 --start 2025-01-01 --freq W
    python builddb.py --pool all --start 2024-01-01 --freq M --refresh

产出（outputs/db/）：
    factors_*.sqlite    每个交易日一张表：10 个风格因子 + market_cap
    price_*.sqlite      每个交易日一张表：oc / cc 前瞻收益 + 价量
    industry_*.sqlite   每个交易日一张表：申万一级行业哑变量
    AllData_*.sqlite    上面三者合并，Barra_Model.py 直接读它
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

import config
from barra_cne5 import fundamentals as F
from barra_cne5.descriptors import build_descriptors
from barra_cne5.prices import PriceStore, load_benchmark_daily
from barra_cne5.style_factors import build_all
from barra_cne5.universe import (attach_industry, export_sw_l1, get_industry_map,
                                 get_universe)
from barra_cne5.utils import LOG, rebalance_dates


# ---------------------------------------------------------------- 面板构造

def _asof_pos(idx: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> np.ndarray:
    """每个再平衡日在价格序列里的位置（取 <= date 的最后一个交易日）。"""
    return np.searchsorted(idx.values.astype("datetime64[ns]"),
                           dates.values.astype("datetime64[ns]"), side="right") - 1


def build_market_cap(universe: pd.DataFrame, dates: pd.DatetimeIndex,
                     prices: dict[str, pd.DataFrame], quotes: pd.DataFrame) -> pd.DataFrame:
    """总市值面板 = 不复权收盘价 × 流通股本 × (总市值/流通市值)。

    腾讯的 f45/f44 给出「总股本/流通股本」比例，用它把新浪的 outstanding_share
    放大到总股本，比直接取快照总市值更贴近历史（股本变动由流通股本变化承载）。
    """
    k_map = quotes.set_index("sina_symbol")["k_share"].to_dict() if not quotes.empty else {}
    cols = {}
    for _, r in universe.iterrows():
        df = prices.get(r["sina_symbol"])
        if df is None or df.empty:
            continue
        k = k_map.get(r["sina_symbol"], np.nan)
        k = 1.0 if not pd.notna(k) else float(k)
        m = (df["close_raw"].astype(float)
             * df["outstanding_share"].astype(float) * k).dropna()
        if m.empty:
            continue
        pos = _asof_pos(m.index, dates)
        vals = np.where(pos >= 0, m.values[np.clip(pos, 0, len(m) - 1)], np.nan)
        cols[r["code6"]] = vals
    return pd.DataFrame(cols, index=dates)


def build_returns(universe: pd.DataFrame, dates: pd.DatetimeIndex,
                  prices: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """前瞻收益：cc = 下一交易日收盘/当日收盘−1；oc = 下一交易日收盘/开盘−1。"""
    cc, oc = {}, {}
    for _, r in universe.iterrows():
        df = prices.get(r["sina_symbol"])
        if df is None or df.empty:
            continue
        c = df["close_adj"].astype(float).values
        o = df["open_adj"].astype(float).values
        pos = _asof_pos(df.index, dates)
        nxt = pos + 1
        ok = (pos >= 0) & (nxt < len(c))
        cc_v = np.full(len(dates), np.nan)
        oc_v = np.full(len(dates), np.nan)
        p, n = pos[ok], nxt[ok]
        with np.errstate(divide="ignore", invalid="ignore"):
            cc_v[ok] = c[n] / c[p] - 1
            oc_v[ok] = c[n] / o[n] - 1
        cc[r["code6"]], oc[r["code6"]] = cc_v, oc_v
    return pd.DataFrame(cc, index=dates), pd.DataFrame(oc, index=dates)


# ---------------------------------------------------------------- 写库

def _write_table(conn: sqlite3.Connection, name: str, df: pd.DataFrame) -> None:
    df.to_sql(name=name, con=conn, if_exists="replace", index=True, index_label="index")


def build(start: str, end: str, freq: str, pool: str, refresh: bool,
          use_forecast: bool, limit: int | None = None) -> dict:
    t0 = time.time()
    dates = rebalance_dates(start, end, freq)
    if len(dates) < 2:
        raise SystemExit("再平衡日不足 2 个，检查 --start/--end/--freq")
    LOG.info("再平衡日 %d 个：%s → %s", len(dates), dates[0].date(), dates[-1].date())

    # 1. 股票池 / 行业
    universe = get_universe(pool, refresh=refresh)
    ind_map = get_industry_map(refresh=refresh)
    universe = attach_industry(universe["code6"], ind_map) \
        .merge(universe[["code6", "sina_symbol"]], on="code6")
    universe = universe.drop_duplicates("code6").reset_index(drop=True)
    if limit:
        universe = universe.head(limit).reset_index(drop=True)
        LOG.warning("试跑模式：只处理前 %d 只", len(universe))
    export_sw_l1(ind_map)

    # 2. 行情 / 财务 / 市值快照 / 盈利预测
    load_benchmark_daily(refresh=refresh)
    pstore = PriceStore()
    prices = pstore.load_many(universe["sina_symbol"].tolist(), refresh=refresh)

    fstore = F.FinancialStore()
    fins = fstore.load_many(universe["code6"].tolist(), refresh=refresh)

    quotes = F.get_market_cap_snapshot(universe["sina_symbol"].tolist(), refresh=refresh)
    forecast = F.get_forecast(refresh=refresh) if use_forecast else None

    # 3. 描述变量 → 风格因子
    desc = build_descriptors(universe, list(dates), prices, fins, quotes,
                             forecast, use_forecast=use_forecast)
    desc.to_parquet(config.OUT_DIR / "descriptors.parquet")

    # 覆盖率体检：某些描述变量（尤其 EPIBS/EGRSF/EGRLF）只对卖方覆盖的股票有值
    # NLSIZE 在截面环节才生成，这里天然为 0，不参与统计
    cov = desc.drop(columns=["NLSIZE"], errors="ignore").notna().mean().sort_values()
    LOG.info("描述变量覆盖率（全样本，低于 99%% 的）：%s",
             ", ".join(f"{k}={v:.0%}" for k, v in cov.items() if v < 0.99) or "全部 >99%")
    cov.to_frame("coverage").to_csv(config.OUT_DIR / "descriptor_coverage.csv",
                                    encoding="utf-8-sig")

    factors = build_all(desc)

    # 4. 市值与收益面板
    mcap = build_market_cap(universe, dates, prices, quotes)
    cc, oc = build_returns(universe, dates, prices)

    industries = sorted(universe["industry_code"].astype(str).unique())
    dummies = pd.get_dummies(universe.set_index("code6")["industry_code"].astype(str))
    dummies = dummies.reindex(columns=industries, fill_value=0).astype(int)

    # 5. 落库
    tag = f"{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}"
    paths = {
        "all": config.DB_DIR / f"AllData_{tag}.sqlite",
        "factor": config.DB_DIR / f"factors_{tag}.sqlite",
        "price": config.DB_DIR / f"price_{tag}.sqlite",
        "industry": config.DB_DIR / f"industry_{tag}.sqlite",
    }
    conns = {}
    if config.WRITE_INTERMEDIATE_DB:
        for k in ("factor", "price", "industry"):
            conns[k] = sqlite3.connect(paths[k])
    conn_all = sqlite3.connect(paths["all"])

    n_written = 0
    for d in dates:
        try:
            fac_cs = factors.xs(d, level=0)
        except KeyError:
            continue
        codes = fac_cs.index

        ind_cs = pd.DataFrame({
            "industry_name": universe.set_index("code6")["industry_name"],
            "industry_code": universe.set_index("code6")["industry_code"].astype(str),
        }).reindex(codes)

        fac_tab = fac_cs.join(mcap.loc[d].rename("market_cap"))
        price_tab = pd.DataFrame({"oc": oc.loc[d].reindex(codes),
                                  "cc": cc.loc[d].reindex(codes)})
        ind_tab = ind_cs.join(dummies.reindex(codes).fillna(0).astype(int))

        merged = ind_tab.join(price_tab).join(fac_tab)
        merged = merged.dropna(subset=["cc", "market_cap"])

        # 样本数必须大于待估参数个数（截距 + 风格 + 实际有成分股的行业），否则回归无解
        present_ind = [c for c in industries if ind_tab[c].abs().sum() > 0]
        k_params = 1 + len(config.STYLE_FACTORS) + len(present_ind)
        if len(merged) < k_params + 5:
            LOG.warning("%s 有效样本 %d 只 < 参数 %d 个，跳过", d.date(), len(merged), k_params)
            continue

        name = f"{d:%Y%m%d}"
        if "factor" in conns:
            _write_table(conns["factor"], name, fac_tab.dropna(subset=["market_cap"]))
            _write_table(conns["price"], name, price_tab)
            _write_table(conns["industry"], name, ind_tab)
        merged["cfactor"] = 1
        _write_table(conn_all, name, merged)
        n_written += 1

    for c in conns.values():
        c.close()
    conn_all.close()

    LOG.info("建库完成：%d 个交易日截面 → %s", n_written, paths["all"])
    LOG.info("耗时 %.1f 秒", time.time() - t0)
    return {"db": str(paths["all"]), "dates": n_written, "pool": pool}


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description="构建 Barra CNE5 数据库（免费数据源）")
    ap.add_argument("--start", default=config.START_DATE)
    ap.add_argument("--end", default=config.END_DATE)
    ap.add_argument("--freq", default=config.REBALANCE_FREQ, choices=["D", "W", "M"])
    ap.add_argument("--pool", default=config.POOL, choices=["csi300", "csi500", "csi1000", "all"])
    ap.add_argument("--refresh", action="store_true", help="忽略缓存，强制重新拉取")
    ap.add_argument("--no-forecast", action="store_true", help="不使用盈利预测（EPIBS/EGRSF/EGRLF）")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 只，用于快速试跑")
    args = ap.parse_args(argv)

    end = args.end or pd.Timestamp.today().strftime("%Y-%m-%d")
    build(args.start, end, args.freq, args.pool, args.refresh,
          not args.no_forecast, args.limit)


if __name__ == "__main__":
    main()
