"""
数据获取层
========
从 akshare 乐咕乐股接口拉取 PE/PB 历史时序，带容错。
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

import akshare as ak

from config import INDICES, PE_COL, PB_COL, DATE_COL

logger = logging.getLogger(__name__)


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
    error: Optional[str] = None            # 失败原因（如果任何数据源挂了）
    stale: bool = False                    # 阶段2/3用：标记是否陈旧

    @property
    def is_ok(self) -> bool:
        return self.pe_df is not None and self.pb_df is not None and self.error is None


def fetch_single_index(idx_cfg: dict) -> IndexRawData:
    """拉取单个指数的 PE/PB 历史"""
    ak_name = idx_cfg["name_akshare"]
    result = IndexRawData(
        name_display=idx_cfg["display_name"],
        name_akshare=ak_name,
        code_cn=idx_cfg["code_cn"],
        is_proxy=idx_cfg.get("is_proxy", False),
        proxy_note=idx_cfg.get("proxy_note", ""),
    )

    # 拉 PE
    try:
        pe_df = ak.stock_index_pe_lg(symbol=ak_name)
        # 只保留日期 + 滚动市盈率
        required = [DATE_COL, PE_COL]
        missing = [c for c in required if c not in pe_df.columns]
        if missing:
            raise ValueError(f"PE接口缺少列: {missing}，实际列: {pe_df.columns.tolist()}")
        pe_df = pe_df[required].copy()
        pe_df[DATE_COL] = pd.to_datetime(pe_df[DATE_COL])
        pe_df = pe_df.dropna(subset=[PE_COL]).sort_values(DATE_COL).reset_index(drop=True)
        result.pe_df = pe_df
        logger.info(f"  ✅ {ak_name} PE: {len(pe_df)}条 ({pe_df[DATE_COL].iloc[0].date()} ~ {pe_df[DATE_COL].iloc[-1].date()})")
    except Exception as e:
        logger.error(f"  ❌ {ak_name} PE拉取失败: {e}")
        result.error = f"PE拉取失败: {e}"
        return result

    # 拉 PB
    try:
        pb_df = ak.stock_index_pb_lg(symbol=ak_name)
        required = [DATE_COL, PB_COL]
        missing = [c for c in required if c not in pb_df.columns]
        if missing:
            raise ValueError(f"PB接口缺少列: {missing}，实际列: {pb_df.columns.tolist()}")
        pb_df = pb_df[required].copy()
        pb_df[DATE_COL] = pd.to_datetime(pb_df[DATE_COL])
        pb_df = pb_df.dropna(subset=[PB_COL]).sort_values(DATE_COL).reset_index(drop=True)
        result.pb_df = pb_df
        logger.info(f"  ✅ {ak_name} PB: {len(pb_df)}条 ({pb_df[DATE_COL].iloc[0].date()} ~ {pb_df[DATE_COL].iloc[-1].date()})")
    except Exception as e:
        logger.error(f"  ❌ {ak_name} PB拉取失败: {e}")
        # 如果 PE 成功但 PB 失败，标记 stale 但不中断（阶段2容错需求）
        result.error = f"PB拉取失败: {e}"
        result.stale = True

    return result


def fetch_all() -> list[IndexRawData]:
    """拉取全部配置指数，任何一个失败都不影响其他"""
    results = []
    for cfg in INDICES:
        logger.info(f"📥 拉取 {cfg['display_name']} ...")
        results.append(fetch_single_index(cfg))
    return results
