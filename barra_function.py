"""纯因子组合求解（WLS 截面回归）。

与原仓库 jackylwj/Barra_factor_model 的算法完全一致，仅做两点工程修补：
  1. 用 ndarray 替代 np.matrix（numpy 2.x 已弃用），数值结果等价
  2. 病态矩阵时退回伪逆，避免单个截面报错中断整轮回测
  3. 允许 rt 含 NaN 时按可用样本对齐

模型：
    r = X·f + u,  Var(u) ∝ 1/√(总市值)   →   W = diag(√cap / Σ√cap)
    约束：行业市值加权因子收益率之和为 0
    解：Ω = R(RᵀXᵀVXR)⁻¹RᵀXᵀV
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


def pure_factor_model(rt, factor_data, style_factors, industry_factors, if_output=False):
    """
    :rt: 收益率，Series
    :factor_data: 因子暴露，DataFrame（须含 market_cap 列）
    :style_factors: 风格因子列表
    :industry_factors: 行业因子列表
    :if_output: 是否把结果落盘为 csv
    :return: (纯因子组合权重矩阵 Omega, 因子收益率向量, 纯因子组合因子暴露矩阵 Z_df)
    """
    cwd = os.path.abspath(os.path.curdir)
    Q, P = len(style_factors), len(industry_factors)
    factor_list = ["cfactor"] + list(style_factors) + list(industry_factors)

    factor_data = factor_data.copy()
    factor_data["cfactor"] = 1
    mkt_cap = factor_data["market_cap"].astype(float)
    factor_data = factor_data[factor_list].astype(float)

    # 与收益率对齐后剔除缺失样本
    rt = pd.Series(rt).astype(float)
    idx = factor_data.dropna().index.intersection(rt.dropna().index)
    factor_data = factor_data.loc[idx]
    rt = rt.loc[idx]
    mkt_cap = mkt_cap.loc[idx]
    if len(idx) < Q + P + 2:
        raise ValueError(f"有效样本不足：{len(idx)}")

    # 1. 权重矩阵：残差波动率反比于市值平方根
    s = np.sqrt(mkt_cap.clip(lower=1.0).values)
    w = s / s.sum()

    N = factor_data.shape[0]
    X = factor_data.values                                     # (N, K)
    K = X.shape[1]

    # 2. 约束矩阵：行业市值加权因子收益率之和为 0
    #    R 为 (K, K-1)：截距 cfactor 不设约束，其余 K-1 个参数由约束确定
    ind = factor_data[list(industry_factors)].values
    ind_w = w @ ind                                            # (P,)
    R = np.zeros((K, K - 1))
    R[:K - 1, :K - 1] = np.identity(K - 1)
    if ind_w[-1] != 0:
        # 参数顺序：[cfactor, Q个风格, P-1个行业]，共 K-1 = Q+P 个自由槽位
        # 行业槽位从索引 1+Q 开始，最后一个行业被约束消去：
        #     f_last = −Σ_{j<P} (w_j / w_last) · f_j
        R[K - 1, 1 + Q:1 + Q + P - 1] = -ind_w[:-1] / ind_w[-1]
    else:
        R[K - 1, 1 + Q:1 + Q + P - 1] = 0.0

    # 3. Ω = R (RᵀXᵀVXR)⁻¹ RᵀXᵀV
    XR = X @ R                                                 # (N, K-1)
    A = XR.T @ (XR * w[:, None])
    try:
        A_inv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        A_inv = np.linalg.pinv(A)
    Omega = R @ A_inv @ R.T @ (X.T * w)                        # (K, N)

    # 4. 因子收益率与纯因子暴露
    factors_return = pd.Series(Omega @ rt.values, index=factor_list, name="factors_return")
    Z_df = pd.DataFrame(Omega @ X, columns=factor_list, index=factor_list)

    Omega_df = pd.DataFrame(Omega, index=factor_list)

    if if_output:
        factors_return.to_csv(os.path.join(cwd, "factors_return.csv"))
        Omega_df.to_csv(os.path.join(cwd, "OMEGA_Mat.csv"))
        Z_df.to_csv(os.path.join(cwd, "factors_exposer.csv"))
    return Omega_df, factors_return, Z_df
