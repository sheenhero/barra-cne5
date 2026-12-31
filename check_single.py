"""
check_single.py —— 单只股票 22 个描述变量体检

对应文档第 7 节落地顺序第 1 步：先跑通单只股票，人工核对数值合理性。
脚本除了打印描述变量，还会做几项口径交叉校验（市值、TTM、CAGR、杠杆）。

用法：
    python check_single.py                 # 默认贵州茅台
    python check_single.py 600887          # 伊利股份
    python check_single.py 600519 --dates 2026-06-30 2026-12-25
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config
from barra_cne5 import fundamentals as F
from barra_cne5.descriptors import DESCRIPTORS, compute_stock
from barra_cne5.prices import PriceStore, load_benchmark_daily, weekly_returns
from barra_cne5.style_factors import build_style_factors
from barra_cne5.universe import to_sina_symbol
from barra_cne5.utils import trading_calendar


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("code", nargs="?", default="600519")
    ap.add_argument("--dates", nargs="*", default=None)
    args = ap.parse_args(argv)

    code6 = str(args.code).zfill(6)
    sym = to_sina_symbol(code6)
    if sym is None:
        raise SystemExit(f"{code6} 不在新浪日线支持范围（北交所/退市）")

    print(f"=== {code6} / {sym} ===")

    px = PriceStore().load(sym, refresh=False)
    if px is None:
        raise SystemExit("日线拉取失败")
    print(f"日线：{px.index.min():%Y-%m-%d} → {px.index.max():%Y-%m-%d}，{len(px)} 行")
    print(px.tail(3)[["close_raw", "close_adj", "turnover", "outstanding_share"]]
          .to_string())

    fin = F.FinancialStore().load(code6)
    if fin is not None:
        print(f"财务：{len(fin)} 个报告期，最新 {fin.index[-1]}")
        print(fin.tail(4)[["equity", "revenue", "net_income", "cfo", "debt_ratio"]]
              .to_string(float_format=lambda v: f"{v:,.4g}"))

    quotes = F.get_quotes([sym])
    k = np.nan
    if not quotes.empty:
        q = quotes.iloc[0]
        k = q["k_share"]
        shares_tx = q["total_mcap"] * 1e8 / q["price"]
        print(f"\n腾讯快照：{q['name']} 现价 {q['price']}，总市值 {q['total_mcap']} 亿，"
              f"总股本 {shares_tx / 1e8:.4f} 亿股")
        print(f"  股本比 k = 总市值/流通市值 = {k:.6f}")

    # 股本口径交叉校验（文档 8.7）
    if not px.empty and pd.notna(k):
        last = px.iloc[-1]
        shares_sina = last["outstanding_share"] * k
        print(f"  sina 流通股本 {last['outstanding_share'] / 1e8:.4f} 亿股 "
              f"× k = 总股本 {shares_sina / 1e8:.4f} 亿股")
        print(f"  当日总市值 = {last['close_raw'] * shares_sina / 1e8:,.2f} 亿元")

    dates = [pd.Timestamp(d) for d in args.dates] if args.dates \
        else list(trading_calendar()[-5:])

    for d in dates:
        if fin is not None:
            p = F.asof_period(list(fin.index), d)
            if p is not None:
                av = F.period_available_date(p)
                print(f"\n[{d:%Y-%m-%d}] 财报口径：{p}（法定披露截止 {av:%Y-%m-%d}）")

    from barra_cne5.prices import load_benchmark_daily
    bench = weekly_returns(load_benchmark_daily()["close"].astype(float))
    fc = F.get_forecast() if config.USE_FORECAST else None
    one = compute_stock(code6, px, dates, fin, k, bench, fc, config.USE_FORECAST)

    if one.empty:
        raise SystemExit("未算出描述变量")

    print("\n=== 22 个描述变量 ===")
    show = one.drop(columns=["code6"]).T
    show.index.name = "descriptor"
    print(show.to_string(float_format=lambda v: f"{v:,.6g}"))

    print("\n=== 风格因子暴露（截面需在全池上算，此处仅做单只自检） ===")
    fake = pd.DataFrame({"LNSIZE": one["LNSIZE"]})
    print(fake.T.to_string())

    # 口径校验
    print("\n=== 口径校验 ===")
    if fin is not None and "debt_ratio" in fin.columns:
        p = F.asof_period(list(fin.index), dates[-1])
        if p is not None and pd.notna(fin.at[p, "debt_ratio"]):
            dr = fin.at[p, "debt_ratio"]
            eq = fin.at[p, "equity"]
            em = fin.at[p, "equity_multiplier"] if "equity_multiplier" in fin.columns else np.nan
            a1 = eq / (1 - dr / 100)
            print(f"总资产（净资产/(1−负债率)）= {a1 / 1e8:,.2f} 亿")
            if pd.notna(em):
                a2 = eq * em
                print(f"总资产（净资产×权益乘数）= {a2 / 1e8:,.2f} 亿，"
                      f"偏差 {a2 / a1 - 1:+.1%}")
                print("  注：实测两者常不一致（权益乘数用归母权益、净资产含少数股东权益），"
                      "本实现以「资产负债率」为准")
        ni = F.ttm_value(fin, "net_income", p) if p else np.nan
        cfo = F.ttm_value(fin, "cfo", p) if p else np.nan
        if pd.notna(ni):
            print(f"归母净利 TTM = {ni / 1e8:,.2f} 亿")
        if pd.notna(cfo):
            print(f"经营现金流 TTM = {cfo / 1e8:,.2f} 亿")

    print("\n提示：单只股票的 z-score 无意义，风格因子需在全池截面上算，"
          "完整链路请跑 builddb.py。")


if __name__ == "__main__":
    main()
