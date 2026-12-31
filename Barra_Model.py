"""
Barra_Model.py —— 纯因子组合求解与风格因子收益（本地化版）

与原版逻辑一致：逐日读合并库 → WLS 截面回归 → 纯因子组合收益 → 累计净值。
改动：
  * 去掉 jqdatasdk 依赖与 auth
  * 自动定位最新的 AllData_*.sqlite
  * 自动剔除全为 0 的行业哑变量（否则约束矩阵奇异）
  * 增加因子收益统计（年化收益 / 波动 / t 值 / IR）与暴露矩阵自检

用法：
    python Barra_Model.py                 # 用最新的 AllData 库
    python Barra_Model.py --db outputs/db/AllData_xxx.sqlite
"""

from __future__ import annotations

import argparse
import glob
import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from barra_function import pure_factor_model

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STYLE_FACTORS = config.STYLE_FACTORS


def find_latest_db(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    files = sorted(glob.glob(str(config.DB_DIR / "AllData_*.sqlite")),
                   key=os.path.getmtime)
    if not files:
        raise SystemExit(f"未找到数据库，请先运行 builddb.py（目录 {config.DB_DIR}）")
    return files[-1]


def load_industry_factors(conn: sqlite3.Connection) -> list[str]:
    """行业因子列表：优先用 sw_l1.csv，缺列时按库内实际存在的补齐。"""
    sw_path = config.ROOT / "sw_l1.csv"
    codes = []
    if sw_path.exists():
        codes = [str(c).zfill(6) for c in pd.read_csv(sw_path, dtype=str).iloc[:, 0]]
    return codes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--score", action="store_true", help="额外输出暴露矩阵自检")
    args = ap.parse_args(argv)

    db_path = find_latest_db(args.db)
    print(f"数据库：{db_path}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE TYPE='table' ORDER BY name")
    tables = [t[0] for t in cur.fetchall()]
    if not tables:
        raise SystemExit("数据库为空")

    ind_all = load_industry_factors(conn)
    factor_list = ["cfactor"] + STYLE_FACTORS + ind_all

    factor_return_dict: dict[str, pd.Series] = {}
    exposure_check = None

    for date in tqdm(tables, desc="纯因子回归", ncols=88):
        table = pd.read_sql_query(f'SELECT * FROM "{date}"', con=conn, index_col="index")
        table.index = table.index.astype(str).str.zfill(6)
        if "cc" not in table.columns:
            continue
        table["cfactor"] = 1

        # 只用库内真实存在的行业列，且剔除全为 0 的行业（否则约束矩阵奇异）
        present = [c for c in ind_all if c in table.columns and table[c].abs().sum() > 0]
        missing = [c for c in ind_all if c not in table.columns]
        if not present:
            present = [c for c in table.columns if c not in
                       (["cfactor", "oc", "cc", "market_cap", "industry_name",
                         "industry_code", "close", "turnover", "amount"] + STYLE_FACTORS)
                       and table[c].abs().sum() > 0]
        if missing and date == tables[0]:
            print(f"提示：{len(missing)} 个行业无成分股，已从约束中剔除")

        fl = ["cfactor"] + STYLE_FACTORS + present
        factor_data = table[[c for c in fl if c in table.columns]]
        if not set(fl).issubset(factor_data.columns):
            continue
        factor_data = factor_data.join(table[["market_cap"]])

        try:
            _, fr, Z = pure_factor_model(table["cc"], factor_data, STYLE_FACTORS,
                                         present, if_output=False)
        except Exception as e:                        # noqa: BLE001
            tqdm.write(f"{date} 回归失败：{e}")
            continue

        factor_return_dict[date] = fr
        if args.score and exposure_check is None:
            exposure_check = Z

    conn.close()

    if not factor_return_dict:
        raise SystemExit("没有任何截面回归成功，检查数据")

    factor_return_df = pd.DataFrame(factor_return_dict).T
    factor_return_df.index.name = "date"
    factor_return_df.index = pd.to_datetime(factor_return_df.index, format="%Y%m%d")
    factor_return_df = factor_return_df.sort_index()

    out_csv = config.OUT_DIR / "factor_returns.csv"
    factor_return_df.to_csv(out_csv, encoding="utf-8-sig")

    # 风格因子累计净值
    style_ret = factor_return_df[[c for c in STYLE_FACTORS if c in factor_return_df.columns]]
    style_cum = (1 + style_ret).cumprod()
    style_cum.to_csv(config.OUT_DIR / "style_factors_cum.csv", encoding="utf-8-sig")

    print("\n风格因子纯因子组合收益（区间累计）：")
    print((style_cum.iloc[-1] - 1).sort_values(ascending=False).to_string(
        float_format=lambda x: f"{x:+.2%}"))

    # 统计：年化 / 波动 / t / IR（按频率折算）
    ann = 252 if len(style_ret) > 200 else (52 if 40 < len(style_ret) <= 200 else 12)
    stats = pd.DataFrame({
        "年化收益": style_ret.mean() * ann,
        "年化波动": style_ret.std(ddof=1) * np.sqrt(ann),
        "t值": style_ret.mean() / style_ret.std(ddof=1) * np.sqrt(len(style_ret)),
        "正收益占比": (style_ret > 0).mean(),
    })
    stats["IR"] = stats["年化收益"] / stats["年化波动"]
    stats.index.name = "factor"
    stats.sort_values("IR", ascending=False).to_csv(
        config.OUT_DIR / "style_factor_stats.csv", encoding="utf-8-sig")
    print("\n因子收益统计：")
    print(stats.sort_values("IR", ascending=False).round(4).to_string())

    # 画图
    fig, ax = plt.subplots(figsize=(11, 6), dpi=130)
    style_cum.plot(ax=ax, linewidth=1.4)
    ax.set_title("Barra CNE5 风格因子纯因子组合累计收益")
    ax.set_ylabel("累计净值")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=8, loc="best")
    fig.tight_layout()
    png = config.OUT_DIR / "style_factor_return.png"
    fig.savefig(png)
    plt.close(fig)

    if args.score and exposure_check is not None:
        exposure_check.to_csv(config.OUT_DIR / "pure_factor_exposure.csv",
                              encoding="utf-8-sig")
        print("\n纯因子暴露矩阵自检（风格因子应≈单位阵，行业块约等于 0）：")
        print(exposure_check.round(3).iloc[:, :12].to_string())

    print(f"\n输出目录：{config.OUT_DIR}")
    for f in ("factor_returns.csv", "style_factors_cum.csv",
              "style_factor_stats.csv", png.name):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
