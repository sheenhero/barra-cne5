"""描述变量 → 风格因子（截面处理）。

流程（每个交易日截面独立做）：
  1. NLSIZE 由 LNSIZE 派生（标准化后取三次方，再对 LNSIZE 正交化取残差）
  2. 每个描述变量 MAD 去极值 → z-score
  3. 按 config.FACTOR_WEIGHTS 加权合成；缺失变量在剩余变量上重新归一化
  4. 合成结果再标准化一次，得到风格因子暴露

原仓库这一步是 jqdatasdk 帮你算好的，这里必须自己实现。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from .utils import LOG, winsorize_mad, zscore


def orthogonalize(y: pd.Series, x: pd.Series) -> pd.Series:
    """y 对 [1, x] 回归取残差（用于 NLSIZE 对 LNSIZE 正交化）。"""
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(df) < 3:
        return pd.Series(np.nan, index=y.index)
    X = np.column_stack([np.ones(len(df)), df["x"].values])
    coef, *_ = np.linalg.lstsq(X, df["y"].values, rcond=None)
    resid = df["y"].values - X @ coef
    return pd.Series(resid, index=df.index).reindex(y.index)


def add_nlsize(cs: pd.DataFrame) -> pd.DataFrame:
    """LNSIZE 标准化 → 三次方 → 对 LNSIZE 正交化。"""
    cs = cs.copy()
    if "LNSIZE" not in cs.columns or cs["LNSIZE"].notna().sum() < 10:
        cs["NLSIZE"] = np.nan
        return cs
    z = zscore(winsorize_mad(cs["LNSIZE"]))
    cs["NLSIZE"] = zscore(orthogonalize(z ** 3, z))
    return cs


def _weights_for(style: str, descs: list[str]) -> dict[str, float]:
    w = config.FACTOR_WEIGHTS.get(style, {})
    w = {k: v for k, v in w.items() if k in descs}
    if config.USE_EQUAL_WEIGHT or not w:
        keys = [k for k in w] or descs
        return {k: 1.0 for k in keys}
    return w


def build_style_factors(cs: pd.DataFrame, styles: list[str] | None = None,
                        verbose: bool = False) -> pd.DataFrame:
    """单个交易日截面：描述变量表 → 风格因子暴露表。"""
    styles = styles or config.STYLE_FACTORS
    cs = add_nlsize(cs)

    # 先统一去极值 + 标准化，避免每个因子重复计算
    z = pd.DataFrame(index=cs.index)
    for c in cs.columns:
        col = cs[c]
        if col.notna().sum() < 10:
            continue
        z[c] = zscore(winsorize_mad(col))

    out = pd.DataFrame(index=cs.index)
    for style in styles:
        w = _weights_for(style, list(z.columns))
        avail = [k for k in w if k in z.columns]
        if not avail:
            out[style] = np.nan
            continue
        wsum = sum(w[k] for k in avail)
        comp = sum(z[k].fillna(0) * w[k] for k in avail) / wsum
        # 全部描述变量都缺失的标的 → NaN（不缺的才给值）
        valid = pd.concat([z[k] for k in avail], axis=1).notna().any(axis=1)
        comp = comp.where(valid)
        out[style] = zscore(comp)

    if config.FILL_MISSING_EXPOSURE:
        out = out.fillna(0.0)
    if verbose:
        LOG.debug("截面 %d 只，缺失处理：%d", len(out), int(out.isna().sum().sum()))
    return out


def build_all(desc_long: pd.DataFrame, styles: list[str] | None = None
              ) -> pd.DataFrame:
    """全区间：长表描述变量 → 宽表风格因子暴露 [date, code6] × styles。"""
    parts = []
    for d, cs in desc_long.groupby(level=0):
        fac = build_style_factors(cs.droplevel(0), styles)
        fac["date"] = d
        fac.index.name = "code6"
        parts.append(fac.reset_index().set_index(["date", "code6"]))
    if not parts:
        raise RuntimeError("描述变量为空，无法合成风格因子")
    out = pd.concat(parts).sort_index()
    LOG.info("风格因子合成完成：%d 行 × %d 个风格因子（%d 个截面）",
             len(out), out.shape[1], out.index.get_level_values(0).nunique())
    return out
