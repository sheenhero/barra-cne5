"""
portfolio_analysis.py —— 股票组合的因子暴露（持仓法）

和 fund_analysis.py 的区别：
    fund_analysis.py       收益法：只有净值 → 回归反推暴露（只能到 10 风格 + 市场）
    portfolio_analysis.py  持仓法：有持仓权重 → Σ(权重 × 个股暴露)（可精确到行业）

输入两种：
    --holdings w.csv       自选组合：股票代码 + 权重（列名不敏感，权重可省=等权）
    --fund 110022          基金季报持仓：自动从 akshare 拉「占净值比例」

日期取库里**不晚于** --date 的最近一个截面（库里是按再平衡日存的）。

用法：
    python portfolio_analysis.py --holdings my.csv --date 2026-12-18
    python portfolio_analysis.py --fund 110022 --date 2025-03-31
    python portfolio_analysis.py --holdings my.csv --date 2026-12-18 --name 我的组合
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sqlite3
from pathlib import Path

import akshare as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from barra_cne5.utils import LOG, retry

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STYLES = config.STYLE_FACTORS
CN_NAME = {
    "size": "规模", "beta": "Beta", "momentum": "动量",
    "residual_volatility": "残差波动", "non_linear_size": "非线性规模",
    "book_to_price_ratio": "账面市值比", "liquidity": "流动性",
    "earnings_yield": "盈利收益率", "growth": "成长", "leverage": "杠杆",
}


# ---------------------------------------------------------------- 取截面

def find_db(path: str | None = None) -> str:
    if path:
        return path
    files = sorted(glob.glob(str(config.DB_DIR / "AllData_*.sqlite")), key=os.path.getmtime)
    if not files:
        raise SystemExit(f"未找到数据库，请先跑 builddb.py（目录 {config.DB_DIR}）")
    return files[-1]


def load_cross_section(db: str, date: str | None) -> tuple[pd.DataFrame, str]:
    conn = sqlite3.connect(db)
    tabs = sorted(t[0] for t in conn.execute(
        "SELECT name FROM sqlite_master WHERE TYPE='table'"))
    if not tabs:
        raise SystemExit("数据库为空")
    target = (date or "").replace("-", "") or "99999999"
    cands = [t for t in tabs if t <= target]
    if not cands:
        raise SystemExit(f"{date} 之前没有任何截面，库里最早是 {tabs[0]}")
    tab = cands[-1]
    df = pd.read_sql_query(f'SELECT * FROM "{tab}"', conn, index_col="index")
    conn.close()
    df.index = df.index.astype(str).str.zfill(6)
    return df, tab


# ---------------------------------------------------------------- 权重

def load_holdings_weights(path: str) -> pd.Series:
    raw = pd.read_csv(path)
    code_col = next((c for c in raw.columns
                     if re.search(r"代码|code|symbol|股票", str(c), re.I)), raw.columns[0])
    w_col = next((c for c in raw.columns
                  if c != code_col and re.search(r"权重|比例|weight|占比|市值", str(c), re.I)), None)
    codes = raw[code_col].astype(str).str.zfill(6)
    if w_col is None:
        LOG.warning("没找到权重列，按等权处理")
        w = pd.Series(1.0, index=codes.values)
    else:
        w = pd.Series(pd.to_numeric(raw[w_col], errors="coerce").values, index=codes.values)
    w = w.groupby(level=0).sum().dropna()
    w = w[w > 0]
    LOG.info("持仓文件：%d 只，权重合计 %.2f", len(w), w.sum())
    return w


@retry()
def _fund_hold(code: str, year: str) -> pd.DataFrame:
    return ak.fund_portfolio_hold_em(symbol=code, date=year)


def load_fund_weights(code: str, date: pd.Timestamp | None) -> tuple[pd.Series, str]:
    """基金季报持仓。取不晚于 date 的最近一个季度。"""
    years = sorted({str(y) for y in range(
        (date.year if date is not None else pd.Timestamp.today().year) - 2,
        (date.year if date is not None else pd.Timestamp.today().year) + 1)})
    frames = []
    for y in years:
        try:
            d = _fund_hold(code, y)
            if d is not None and not d.empty:
                frames.append(d)
        except Exception as e:                        # noqa: BLE001
            LOG.debug("%s 年持仓拉取失败：%s", y, e)
    if not frames:
        raise SystemExit(f"基金 {code} 未取到持仓")

    raw = pd.concat(frames, ignore_index=True)
    raw["季度_dt"] = raw["季度"].astype(str).str.extract(r"(\d{4})年(\d)季度") \
        .apply(lambda s: pd.to_datetime(f"{s[0]}-{int(s[1]) * 3:02d}-01", errors="coerce"), axis=1)
    raw = raw.dropna(subset=["季度_dt"])
    limit = date if date is not None else pd.Timestamp.today()
    raw = raw[raw["季度_dt"] <= limit]
    if raw.empty:
        raise SystemExit(f"{limit:%Y-%m-%d} 之前没有可用季报持仓")
    q = raw["季度_dt"].max()
    cur = raw[raw["季度_dt"] == q]

    w = pd.Series(pd.to_numeric(cur["占净值比例"], errors="coerce").values,
                  index=cur["股票代码"].astype(str).str.zfill(6).values)
    w = w.groupby(level=0).sum().dropna()
    LOG.info("基金 %s 持仓：%s，%d 只，股票占净值 %.1f%%",
             code, cur["季度"].iloc[0], len(w), w.sum())
    return w, cur["季度"].iloc[0]


# ---------------------------------------------------------------- 主流程

def run(holdings=None, fund=None, date=None, name=None, db=None, outdir=None):
    db_path = find_db(db)
    cs, tab = load_cross_section(db_path, date)
    asof = pd.Timestamp(f"{tab[:4]}-{tab[4:6]}-{tab[6:]}")
    LOG.info("截面：%s（%d 只）", asof.date(), len(cs))

    if fund:
        w, qlabel = load_fund_weights(fund, pd.Timestamp(date) if date else None)
        label = name or f"基金{fund}"
    elif holdings:
        w = load_holdings_weights(holdings)
        label = name or Path(holdings).stem
    else:
        raise SystemExit("必须给 --holdings 或 --fund")

    # 覆盖率：库外持股（非股票池成分）无法算暴露
    in_pool = w.index.intersection(cs.index)
    cov = w.loc[in_pool].sum() / w.sum() if w.sum() else 0
    miss = w.drop(index=in_pool, errors="ignore")
    LOG.info("覆盖 %.1f%% 的权重（%d/%d 只）", cov * 100, len(in_pool), len(w))
    if len(miss) and len(miss) <= 15:
        LOG.warning("库外标的（未计入）：%s",
                    ", ".join(f"{k}({v:.1f})" for k, v in miss.sort_values(ascending=False).items()))

    # 权重归一（在已覆盖部分内部重新归一，避免暴露被系统性缩小）
    ww = w.loc[in_pool] / w.loc[in_pool].sum()
    exp = (cs.loc[in_pool, STYLES].astype(float).mul(ww, axis=0)).sum()
    pool_mean = cs[STYLES].astype(float).mean()
    pool_med = cs[STYLES].astype(float).median()

    table = pd.DataFrame({
        "组合暴露": exp,
        "池内均值": pool_mean,
        "池内中位数": pool_med,
        "相对池内": exp - pool_mean,
    })
    table.index = [f"{CN_NAME.get(i, i)}({i})" for i in table.index]

    print(f"\n===== {label} · 组合风格暴露（持仓法，{asof:%Y-%m-%d}）=====")
    print(f"股票持仓 {len(w)} 只，权重覆盖 {cov:.1%}")
    print(table.round(4).to_string())

    # 行业分布
    ind = cs.loc[in_pool].groupby("industry_name").apply(
        lambda d: ww[d.index].sum(), include_groups=False).sort_values(ascending=False)
    print(f"\n行业权重（前 8）：")
    print((ind.head(8) * 100).map(lambda v: f"{v:5.2f}%").to_string())

    # 落盘
    out = Path(outdir) if outdir else config.OUT_DIR / "portfolio" / re.sub(r"[^\w-]", "_", label)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "exposure.csv", encoding="utf-8-sig")
    ind.to_frame("权重").to_csv(out / "industry_weight.csv", encoding="utf-8-sig")
    pd.DataFrame({"代码": ww.index, "权重": ww.values}).to_csv(
        out / "weights_used.csv", index=False, encoding="utf-8-sig")

    # 图：组合 vs 池内均值
    fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
    y = np.arange(len(STYLES))
    ax.barh(y - 0.2, table["组合暴露"].values, height=0.38, label="组合", color="#185FA5")
    ax.barh(y + 0.2, table["池内均值"].values, height=0.38, label="池内均值",
            color="#B4B2A9")
    ax.set_yticks(y)
    ax.set_yticklabels([CN_NAME.get(s, s) for s in STYLES], fontsize=9)
    ax.axvline(0, color="#5F5E5A", lw=0.8)
    ax.set_xlabel("风格暴露（截面 z-score）")
    ax.set_title(f"{label} 风格暴露 vs 股票池均值（{asof:%Y-%m-%d}）")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "portfolio_exposure.png")
    plt.close(fig)

    print(f"\n输出目录：{out}")
    return table, ind


def main(argv=None):
    ap = argparse.ArgumentParser(description="股票组合风格暴露（持仓法）")
    ap.add_argument("--holdings", default=None, help="持仓 CSV：代码 + 权重")
    ap.add_argument("--fund", default=None, help="基金代码，自动拉季报持仓")
    ap.add_argument("--date", default=None, help="分析日期 YYYY-MM-DD（取不晚于该日的截面）")
    ap.add_argument("--name", default=None)
    ap.add_argument("--db", default=None)
    args = ap.parse_args(argv)
    run(args.holdings, args.fund, args.date, args.name, args.db)


if __name__ == "__main__":
    main()
