"""
fund_analysis.py —— 基金的风格归因（收益法 / 净值法）

思路：Barra 模型解出的 10 个风格因子收益是「纯因子组合」的收益率序列。
把基金净值收益对它做时间序列回归，回归系数就是基金的风格暴露（beta）。

    r_fund,t = α + β_mkt·f_market,t + Σ_k β_k·f_k,t + ε_t

这与 Barra 的截面模型是两个不同用途：
    builddb.py + Barra_Model.py  = 横截面，估因子收益（需要几百只股票）
    fund_analysis.py             = 时间序列，估某一只组合/基金对因子的暴露

数据来源：
    --code 110022      按基金代码自动拉累计净值（akshare 天天基金）
    --nav nav.csv      自带净值文件（需含日期列 + 净值列，列名不敏感）

用法：
    python fund_analysis.py --code 110022
    python fund_analysis.py --code 110022 --start 2025-06-01 --window 26
    python fund_analysis.py --nav my_fund.csv --name 我的组合
"""

from __future__ import annotations

import argparse
import re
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


# ---------------------------------------------------------------- 取数

def load_factor_returns(path: str | Path | None = None) -> pd.DataFrame:
    """读 Barra_Model.py 产出的因子收益（纯因子组合收益，前瞻一期）。"""
    path = Path(path) if path else config.OUT_DIR / "factor_returns.csv"
    if not path.exists():
        raise SystemExit(f"未找到因子收益 {path}，请先跑 builddb.py 和 Barra_Model.py")
    fr = pd.read_csv(path, index_col=0, parse_dates=True)
    fr.index.name = "date"
    keep = (["cfactor"] if "cfactor" in fr.columns else []) + \
           [s for s in STYLES if s in fr.columns]
    return fr[keep].sort_index().dropna(how="all")


@retry()
def _fetch_nav(code: str) -> pd.DataFrame:
    """累计净值优先（分红再投），拿不到退回单位净值。"""
    for indicator in ("累计净值走势", "单位净值走势"):
        try:
            df = ak.fund_open_fund_info_em(symbol=code, indicator=indicator)
            col = "累计净值" if "累计净值" in df.columns else "单位净值"
            out = df[["净值日期", col]].copy()
            out.columns = ["date", "nav"]
            return out
        except Exception as e:                        # noqa: BLE001
            LOG.debug("%s 用 %s 拉取失败：%s", code, indicator, e)
    raise RuntimeError(f"基金 {code} 净值拉取失败")


def load_nav(code: str | None = None, nav_path: str | None = None) -> pd.Series:
    if nav_path:
        raw = pd.read_csv(nav_path)
        date_col = next((c for c in raw.columns
                         if re.search(r"日期|date|时间|nav_date", str(c), re.I)), raw.columns[0])
        val_col = next((c for c in raw.columns
                        if c != date_col and pd.api.types.is_numeric_dtype(raw[c])), None)
        if val_col is None:
            raise SystemExit(f"没在 {nav_path} 里找到净值列，列名：{list(raw.columns)}")
        s = pd.Series(pd.to_numeric(raw[val_col], errors="coerce").values,
                      index=pd.to_datetime(raw[date_col], errors="coerce"))
        s = s.dropna().sort_index()
        LOG.info("净值文件：%s，%d 条，%s → %s",
                 Path(nav_path).name, len(s), s.index.min().date(), s.index.max().date())
        return s

    if not code:
        raise SystemExit("要么给 --code，要么给 --nav")
    df = _fetch_nav(code)
    s = pd.Series(pd.to_numeric(df["nav"], errors="coerce").values,
                  index=pd.to_datetime(df["date"], errors="coerce")).dropna().sort_index()
    LOG.info("基金 %s：%d 条净值，%s → %s",
             code, len(s), s.index.min().date(), s.index.max().date())
    return s


# ---------------------------------------------------------------- 对齐

def load_market(fr_index: pd.DatetimeIndex, symbol: str | None = None) -> pd.Series:
    """真实指数同期前瞻收益。

    为什么不直接用模型里的 cfactor 当市场因子：
    股票池是「当前指数成分」回溯，存在生存者偏差，cfactor 的收益会被显著高估
    （实测沪深300 池 2025-2026 市值加权 +16%，真实指数仅 +5.7%）。
    用真实指数收益做市场因子，归因结果才不至于失真。
    """
    from barra_cne5.prices import load_benchmark_daily
    b = load_benchmark_daily(symbol or config.BENCHMARK)["close"].astype(float)
    pos = np.searchsorted(b.index.values.astype("datetime64[ns]"),
                          fr_index.values.astype("datetime64[ns]"), side="right") - 1
    at = pd.Series(np.nan, index=fr_index)
    ok = pos >= 0
    at[ok] = b.values[pos[ok]]
    return (at.shift(-1) / at - 1).rename("market")


def align_returns(nav: pd.Series, fr: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """把净值收益对齐到因子收益的期次。

    factor_returns 的每一行是「从该日到下一期」的前瞻收益，
    所以净值也要取同区间：r_t = nav(下一期) / nav(t) − 1。
    """
    dates = fr.index
    pos = np.searchsorted(nav.index.values.astype("datetime64[ns]"),
                          dates.values.astype("datetime64[ns]"), side="right") - 1
    ok = pos >= 0
    nav_at = pd.Series(np.nan, index=dates)
    nav_at[ok] = nav.values[pos[ok]]

    r = nav_at.shift(-1) / nav_at - 1        # 前瞻一期收益
    df = pd.concat([r.rename("fund"), fr], axis=1, sort=True)
    df = df.dropna(subset=["fund"])
    # 极端值保护：单期涨跌超过 60% 一般是数据错（拆分/净值跳变）
    bad = df["fund"].abs() > 0.6
    if bad.any():
        LOG.warning("剔除 %d 期异常净值变动（>60%%）", int(bad.sum()))
        df = df[~bad]
    return df["fund"], df.drop(columns=["fund"])


# ---------------------------------------------------------------- 回归

def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """带截距 OLS，返回 (系数[含截距], R², 残差)。"""
    Xc = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    resid = y - Xc @ coef
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return coef, r2, resid


def full_sample(y: pd.Series, X: pd.DataFrame) -> pd.DataFrame:
    coef, r2, resid = ols(y.values, X.values)
    n, k = len(y), X.shape[1]
    dof = max(n - k - 1, 1)
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.inv(np.column_stack([np.ones(n), X.values]).T
                                 @ np.column_stack([np.ones(n), X.values]))
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(k + 1, np.nan)

    rows = [{"因子": "alpha(年化)", "暴露": coef[0] * _periods_per_year(len(y)),
             "t值": coef[0] / se[0] if se[0] else np.nan}]
    for i, c in enumerate(X.columns):
        rows.append({"因子": c, "暴露": coef[i + 1],
                     "t值": coef[i + 1] / se[i + 1] if se[i + 1] else np.nan})
    out = pd.DataFrame(rows).set_index("因子")
    out.attrs["r2"] = r2
    out.attrs["n"] = n
    out.attrs["resid_vol"] = float(resid.std(ddof=1)) * np.sqrt(_periods_per_year(n))
    return out


def rolling_exposure(y: pd.Series, X: pd.DataFrame, window: int) -> pd.DataFrame:
    """滚动窗口暴露，用来看风格漂移。"""
    rows = {}
    for i in range(window, len(y) + 1):
        yy = y.iloc[i - window:i]
        XX = X.iloc[i - window:i]
        coef, r2, _ = ols(yy.values, XX.values)
        rows[y.index[i - 1]] = dict(zip(["alpha"] + list(X.columns), coef)) | {"R2": r2}
    return pd.DataFrame(rows).T


def _periods_per_year(n_obs: int) -> int:
    """按观测数猜频率，用于年化。"""
    return 252 if n_obs > 200 else (52 if n_obs > 40 else 12)


# ---------------------------------------------------------------- 主流程

def run(code=None, nav_path=None, start=None, end=None, window=None,
        name=None, fr_path=None, bench=None, use_country=False):
    fr = load_factor_returns(fr_path)
    if start:
        fr = fr[fr.index >= pd.Timestamp(start)]
    if end:
        fr = fr[fr.index <= pd.Timestamp(end)]
    if len(fr) < 20:
        raise SystemExit(f"因子收益期数不足（{len(fr)} 期），检查区间或先重建库")

    nav = load_nav(code, nav_path)
    label = name or (f"基金{code}" if code else Path(nav_path).stem)
    y, X = align_returns(nav, fr)

    # 市场因子：默认用真实指数收益，可选保留模型里的 cfactor
    if not use_country:
        X = X.drop(columns=[c for c in ["cfactor"] if c in X.columns])
        X.insert(0, "market", load_market(X.index, bench))
    X = X.dropna(axis=1, how="all")
    # 市场因子的末期前瞻收益会缺（没有下一期），整行剔除保证 X 无缺失
    mask = X.notna().all(axis=1)
    y, X = y[mask], X[mask]

    if len(y) < 20:
        raise SystemExit(f"净值与因子收益重叠期数不足（{len(y)} 期），检查区间")

    ppy = _periods_per_year(len(y))
    window = window or min(52, max(26, len(y) // 3))

    exp = full_sample(y, X)
    roll = rolling_exposure(y, X, window)

    print(f"\n===== {label} · 风格归因（收益法）=====")
    print(f"区间 {y.index[0]:%Y-%m-%d} → {y.index[-1]:%Y-%m-%d}，共 {len(y)} 期"
          f"（约 {ppy} 期/年）")
    print(f"基金年化收益 {y.mean() * ppy:+.2%}，年化波动 {y.std(ddof=1) * np.sqrt(ppy):.2%}")
    print(f"回归 R² = {exp.attrs['r2']:.4f}，残差年化波动 {exp.attrs['resid_vol']:.2%}")
    print(f"（R² 含义：基金收益里有多少能被风格因子解释，剩下的是选股/行业等特异收益）\n")

    show = exp.copy()
    show["暴露"] = show["暴露"].map(lambda v: f"{v:+.4f}")
    show["t值"] = show["t值"].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "-")
    print(show.to_string())

    # 静态归因：暴露 × 期间累计因子收益
    contrib = pd.Series({c: exp.loc[c, "暴露"] * X[c].sum()
                         for c in X.columns if c in exp.index})
    print("\n期间累计风格贡献（暴露 × 因子累计收益，假设暴露不变）：")
    print((contrib.sort_values(ascending=False)
           .map(lambda v: f"{v:+.2%}")).to_string())

    # 落盘
    outdir = config.OUT_DIR / "fund" / re.sub(r"[^\w-]", "_", str(label))
    outdir.mkdir(parents=True, exist_ok=True)
    exp.to_csv(outdir / "exposure.csv", encoding="utf-8-sig")
    roll.to_csv(outdir / "rolling_exposure.csv", encoding="utf-8-sig")
    contrib.to_frame("累计贡献").to_csv(outdir / "attribution.csv", encoding="utf-8-sig")
    pd.DataFrame({"fund": y}).join(X).to_csv(outdir / "aligned_returns.csv",
                                             encoding="utf-8-sig")

    # 画图
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), dpi=130,
                             gridspec_kw={"height_ratios": [1.1, 1]})
    ax = axes[0]
    cum_fund = (1 + y).cumprod() - 1
    fitted = pd.Series(X.values @ exp.loc[X.columns, "暴露"].values
                       + exp.loc["alpha(年化)", "暴露"] / ppy, index=y.index)
    cum_fit = (1 + fitted).cumprod() - 1
    ax.plot(cum_fund.index, cum_fund * 100, label="基金实际累计收益", lw=1.6, color="#185FA5")
    ax.plot(cum_fit.index, cum_fit * 100, label="风格因子能解释的部分", lw=1.3,
            color="#BA7517", ls="--")
    ax.set_title(f"{label} 累计收益 vs 风格可解释部分（R²={exp.attrs['r2']:.2f}）")
    ax.set_ylabel("累计收益 (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    top = roll[STYLES].abs().mean().sort_values(ascending=False).index[:4] \
        if len(roll) else []
    for c in top:
        ax.plot(roll.index, roll[c], lw=1.4, label=c)
    ax.axhline(0, color="#888780", lw=0.8)
    ax.set_title(f"滚动 {window} 期风格暴露（取平均绝对值最大的 4 个）")
    ax.set_ylabel("暴露")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, ncol=4, loc="best")
    fig.tight_layout()
    png = outdir / "fund_style.png"
    fig.savefig(png)
    plt.close(fig)

    print(f"\n输出目录：{outdir}")
    return {"exposure": exp, "rolling": roll, "contrib": contrib, "png": png}


def main(argv=None):
    ap = argparse.ArgumentParser(description="基金风格归因（收益法）")
    ap.add_argument("--code", default=None, help="基金代码，如 110022")
    ap.add_argument("--nav", default=None, help="自带净值 CSV")
    ap.add_argument("--name", default=None, help="输出用的名称")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--window", type=int, default=None, help="滚动窗口期数")
    ap.add_argument("--fr", default=None, help="因子收益文件路径")
    ap.add_argument("--bench", default=None, help="市场因子用的指数，默认沪深300")
    ap.add_argument("--use-country", action="store_true",
                    help="用模型里的 cfactor 当市场因子（有生存者偏差，不建议）")
    args = ap.parse_args(argv)

    if not args.code and not args.nav:
        ap.error("必须提供 --code 或 --nav")
    run(args.code, args.nav, args.start, args.end, args.window, args.name, args.fr,
        args.bench, args.use_country)


if __name__ == "__main__":
    main()
