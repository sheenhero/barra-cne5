"""股票池与行业分类。

原仓库用 jqdatasdk 的 get_index_stocks / get_industry，
这里换成 akshare 的中证指数成分 + 申万一级行业成分，均落盘缓存。
"""

from __future__ import annotations

import time

import akshare as ak
import pandas as pd

import config
from .utils import LOG, retry

POOL_MAP = {"csi300": "000300", "csi500": "000905", "csi1000": "000852"}
UNKNOWN_INDUSTRY = ("000000", "未分类")


def to_sina_symbol(code: str) -> str | None:
    """6 位代码 → 新浪符号（sh/sz/bj 前缀）。北交所返回 None。"""
    code = str(code).zfill(6)
    if code.startswith(("600", "601", "603", "605", "688", "689", "900")):
        return "sh" + code
    if code.startswith(("000", "001", "002", "003", "200", "300", "301")):
        return "sz" + code
    return None          # 北交所/退市，新浪日线不可用


def to_code6(symbol: str) -> str:
    return str(symbol)[-6:]


@retry()
def _fetch_pool_csindex(index_code: str) -> pd.DataFrame:
    return ak.index_stock_cons_csindex(symbol=index_code)


def get_universe(pool: str | None = None, refresh: bool = False) -> pd.DataFrame:
    """返回 DataFrame[code6, sina_symbol, name]，已剔除新浪不支持的市场。"""
    pool = (pool or config.POOL).lower()
    path = config.META_CACHE / f"universe_{pool}.parquet"

    if path.exists() and not refresh:
        if (time.time() - path.stat().st_mtime) < 24 * 3600:
            df = pd.read_parquet(path)
            LOG.info("股票池 %s 命中缓存：%d 只", pool, len(df))
            return df

    if pool == "all":
        raw = ak.stock_info_a_code_name().rename(columns={"code": "code6", "name": "name"})
        raw["code6"] = raw["code6"].astype(str).str.zfill(6)
    elif pool in POOL_MAP:
        cons = _fetch_pool_csindex(POOL_MAP[pool])
        raw = pd.DataFrame({
            "code6": cons["成分券代码"].astype(str).str.zfill(6),
            "name": cons["成分券名称"],
        })
    else:
        raise ValueError(f"未知股票池: {pool}（可选 {list(POOL_MAP)} / all）")

    raw = raw.drop_duplicates("code6")
    raw["sina_symbol"] = raw["code6"].map(to_sina_symbol)
    dropped = raw["sina_symbol"].isna().sum()
    raw = raw.dropna(subset=["sina_symbol"]).reset_index(drop=True)
    if dropped:
        LOG.warning("剔除 %d 只新浪日线不支持的标的（北交所/退市）", dropped)

    raw.to_parquet(path, index=False)
    LOG.info("股票池 %s：%d 只（已落盘 %s）", pool, len(raw), path.name)
    return raw


@retry()
def _sw_l1_info() -> pd.DataFrame:
    return ak.index_first_info_sw()


@retry()
def _sw_components(sw_code: str) -> pd.DataFrame:
    return ak.index_component_sw(symbol=sw_code)


def get_industry_map(refresh: bool = False, ttl_days: float = 7.0) -> pd.DataFrame:
    """申万一级行业映射：code6 → industry_code / industry_name。

    拼接方式：先取 31 个一级行业列表，再逐行业拉成分股。
    行业分类变动很慢，缓存 7 天。
    """
    path = config.META_CACHE / "industry_sw_l1.parquet"
    if path.exists() and not refresh:
        age = (time.time() - path.stat().st_mtime) / 86400
        if age < ttl_days:
            df = pd.read_parquet(path)
            df["code6"] = df["code6"].astype(str).str.zfill(6)
            df["industry_code"] = df["industry_code"].astype(str)
            LOG.info("行业映射命中缓存：%d 只 / %d 个行业",
                     len(df), df["industry_code"].nunique())
            return df

    info = _sw_l1_info()
    frames = []
    for _, row in info.iterrows():
        sw_code = str(row["行业代码"]).split(".")[0]        # 801010.SI → 801010
        try:
            cons = _sw_components(sw_code)
        except Exception as e:                              # noqa: BLE001
            LOG.warning("行业 %s 成分股拉取失败：%s", sw_code, e)
            continue
        frames.append(pd.DataFrame({
            "code6": cons["证券代码"].astype(str).str.zfill(6),
            "industry_code": sw_code,
            "industry_name": row["行业名称"],
        }))

    if not frames:
        raise RuntimeError("申万行业映射全部拉取失败，检查网络或 akshare 版本")

    df = pd.concat(frames, ignore_index=True).drop_duplicates("code6")
    df.to_parquet(path, index=False)
    LOG.info("行业映射构建完成：%d 只 / %d 个行业 → %s",
             len(df), df["industry_code"].nunique(), path.name)
    return df


def attach_industry(codes: pd.Series | list, ind_map: pd.DataFrame | None = None
                    ) -> pd.DataFrame:
    """给股票池贴上行业标签，未匹配的归入「未分类」。"""
    ind_map = ind_map if ind_map is not None else get_industry_map()
    codes = pd.DataFrame({"code6": pd.Series(codes).astype(str).str.zfill(6)})
    out = codes.merge(ind_map, on="code6", how="left")
    miss = out["industry_code"].isna().sum()
    if miss:
        LOG.warning("%d 只标的不在申万一级行业成分内，归入「未分类」", miss)
    out["industry_code"] = out["industry_code"].fillna(UNKNOWN_INDUSTRY[0])
    out["industry_name"] = out["industry_name"].fillna(UNKNOWN_INDUSTRY[1])
    return out


def export_sw_l1(industry_map: pd.DataFrame | None = None) -> pd.DataFrame:
    """重新生成 sw_l1.csv（原仓库这份是 2014 版申万，只有 28 个行业）。"""
    industry_map = industry_map if industry_map is not None else get_industry_map()
    tab = (industry_map.groupby(["industry_code", "industry_name"])
           .size().reset_index(name="成份个数")
           .sort_values("industry_code"))
    tab.to_csv(config.ROOT / "sw_l1.csv", index=False)
    LOG.info("sw_l1.csv 已更新：%d 个申万一级行业", len(tab))
    return tab
