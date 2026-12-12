"""
数据获取层
========
从 akshare 乐咕乐股接口拉取 PE/PB 历史时序，带容错 + 本地 parquet 缓存。
网络挂时自动回退到缓存，标记 stale=True。
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

import akshare as ak

from config import INDICES, PE_COL, PB_COL, DATE_COL

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).parent / "_cache_plus"
_CACHE_DIR.mkdir(exist_ok=True)


@dataclass
class IndexRawData:
    """某个指数的原始PE/PB历史数据"""
    name_display: str
    name_akshare: str
    code_cn: str
    is_proxy: bool
    proxy_note: str = ""
    pe_df: Optional[pd.DataFrame] = None   # 含 DATE_COL + PE_COL
    pb_df: Optional[pd.DataFrame] = None   # 含 DATE_COL + PB_COL
    error: Optional[str] = None            # 失败原因
    stale: bool = False                    # 数据源挂了但用了缓存

    @property
    def is_ok(self) -> bool:
        return self.pe_df is not None and self.pb_df is not None


def _cache_load(name: str) -> Optional[pd.DataFrame]:
    p = _CACHE_DIR / f"{name}.parquet"
    if p.exists():
        try:
            return pd.read_parquet(p)
        except Exception:
            return None
    return None


def _cache_save(df: pd.DataFrame, name: str):
    try:
        df.to_parquet(_CACHE_DIR / f"{name}.parquet", index=False)
    except Exception:
        pass


def fetch_single_index(idx_cfg: dict) -> IndexRawData:
    """拉取单个指数 PE/PB，网络失败自动回退本地缓存"""
    ak_name = idx_cfg["name_akshare"]
    result = IndexRawData(
        name_display=idx_cfg["display_name"],
        name_akshare=ak_name,
        code_cn=idx_cfg["code_cn"],
        is_proxy=idx_cfg.get("is_proxy", False),
        proxy_note=idx_cfg.get("proxy_note", ""),
    )

    # --- PE ---
    pe_cache = _cache_load(f"pe_{ak_name}")
    try:
        pe_df = ak.stock_index_pe_lg(symbol=ak_name)
        required = [DATE_COL, PE_COL]
        pe_df = pe_df[required].copy()
        pe_df[DATE_COL] = pd.to_datetime(pe_df[DATE_COL])
        pe_df = pe_df.dropna(subset=[PE_COL]).sort_values(DATE_COL).reset_index(drop=True)
        _cache_save(pe_df, f"pe_{ak_name}")
        result.pe_df = pe_df
        logger.info(f"  ✅ {ak_name} PE: {len(pe_df)}条")
    except Exception as e:
        logger.warning(f"  ⚠️ {ak_name} PE 网络失败: {str(e)[:50]}")
        if pe_cache is not None:
            result.pe_df = pe_cache
            result.stale = True
            logger.info(f"     回退缓存: {len(pe_cache)}条 ({pe_cache[DATE_COL].iloc[-1].date()})")
        else:
            result.error = f"PE拉取失败(无缓存): {str(e)[:50]}"
            return result

    # --- PB ---
    pb_cache = _cache_load(f"pb_{ak_name}")
    try:
        pb_df = ak.stock_index_pb_lg(symbol=ak_name)
        required = [DATE_COL, PB_COL]
        pb_df = pb_df[required].copy()
        pb_df[DATE_COL] = pd.to_datetime(pb_df[DATE_COL])
        pb_df = pb_df.dropna(subset=[PB_COL]).sort_values(DATE_COL).reset_index(drop=True)
        _cache_save(pb_df, f"pb_{ak_name}")
        result.pb_df = pb_df
        logger.info(f"  ✅ {ak_name} PB: {len(pb_df)}条")
    except Exception as e:
        logger.warning(f"  ⚠️ {ak_name} PB 网络失败: {str(e)[:50]}")
        if pb_cache is not None:
            result.pb_df = pb_cache
            result.stale = True
            logger.info(f"     回退缓存: {len(pb_cache)}条")
        else:
            result.error = f"PB拉取失败(无缓存): {str(e)[:50]}"
            result.stale = True

    return result


def fetch_all() -> list[IndexRawData]:
    """拉取全部配置指数"""
    results = []
    for cfg in INDICES:
        logger.info(f"📥 拉取 {cfg['display_name']} ...")
        results.append(fetch_single_index(cfg))
    return results
