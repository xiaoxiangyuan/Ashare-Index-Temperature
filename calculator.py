"""
分位计算 & 温度逻辑
==================
温度 = PE历史分位 * 50% + PB历史分位 * 50%
历史窗口优先全历史，样本不足5年的加"样本不足"标签。
"""

from __future__ import annotations  # 让 Optional/List 等注解延迟求值，兼容 Python 3.11

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import (
    TEMPERATURE_HIGH,
    TEMPERATURE_LOW,
    MIN_HISTORY_YEARS,
    DEFAULT_HISTORY_YEARS,
    PE_COL,
    PB_COL,
    DATE_COL,
)
from fetcher import IndexRawData

logger = logging.getLogger(__name__)


@dataclass
class IndexTempResult:
    """单个指数的温度计算结果"""
    name_display: str
    name_akshare: str
    code_cn: str
    is_proxy: bool
    proxy_note: str

    pe_percentile: Optional[float]   # 0-100
    pb_percentile: Optional[float]   # 0-100
    temperature: Optional[float]     # 0-100
    status: str                      # "低估" / "中性" / "高估" / "数据不足" / "拉取失败"

    sample_years: float              # 实际历史样本年限
    sample_insufficient: bool        # 是否样本不足
    latest_date: Optional[str]      # 最新数据日期

    pe_latest: Optional[float]      # PE当前值
    pb_latest: Optional[float]      # PB当前值

    stale: bool = False
    error: str = ""


def _calc_percentile(series: pd.Series, current_val: float) -> float:
    """
    计算 current_val 在历史 series 中的分位（0-100）。
    series 不含 current_val 本身的话更准确，但这里历史月度值已包含最新。
    用 pandas rank 避免边界值偏差。
    """
    if len(series) < 2:
        return 0.0
    # 把当前值加进去一起排名
    combined = pd.concat([series, pd.Series([current_val])])
    rank = combined.rank(pct=True).iloc[-1]  # 新增行的分位
    return round(rank * 100, 2)


def _estimate_sample_years(df: pd.DataFrame) -> float:
    """估计样本覆盖年限"""
    if df is None or len(df) == 0:
        return 0.0
    span = df[DATE_COL].iloc[-1] - df[DATE_COL].iloc[0]
    return round(span.days / 365.25, 1)


def _apply_window(df: pd.DataFrame, years: float) -> pd.DataFrame:
    """截取最近 N 年的窗口，超出全历史则返回全量"""
    cutoff = df[DATE_COL].iloc[-1] - pd.DateOffset(years=int(years))
    # 用 timedelta 近似小数年
    if years % 1 > 0:
        cutoff = df[DATE_COL].iloc[-1] - pd.Timedelta(days=int(years * 365.25))
    return df[df[DATE_COL] >= cutoff].reset_index(drop=True)


def calculate_single(raw: IndexRawData) -> IndexTempResult:
    """计算单个指数的温度"""
    result = IndexTempResult(
        name_display=raw.name_display,
        name_akshare=raw.name_akshare,
        code_cn=raw.code_cn,
        is_proxy=raw.is_proxy,
        proxy_note=raw.proxy_note,
        pe_percentile=None,
        pb_percentile=None,
        temperature=None,
        status="拉取失败" if raw.error else "数据不足",
        sample_years=0.0,
        sample_insufficient=True,
        latest_date=None,
        pe_latest=None,
        pb_latest=None,
        stale=raw.stale,
        error=raw.error or "",
    )

    if not raw.is_ok:
        return result

    # 合并 PE / PB（按日期对齐）
    pe = raw.pe_df.copy()
    pb = raw.pb_df.copy()
    merged = pd.merge(pe, pb, on=DATE_COL, how="inner").sort_values(DATE_COL).reset_index(drop=True)

    if len(merged) < 12:  # 至少一年月频
        result.status = "数据不足"
        result.sample_years = _estimate_sample_years(merged)
        result.sample_insufficient = True
        return result

    result.sample_years = _estimate_sample_years(merged)
    result.sample_insufficient = result.sample_years < MIN_HISTORY_YEARS

    # 截取窗口：优先 10 年，不够就全历史
    if result.sample_years > DEFAULT_HISTORY_YEARS:
        pe_win = _apply_window(pe, DEFAULT_HISTORY_YEARS)
        pb_win = _apply_window(pb, DEFAULT_HISTORY_YEARS)
    else:
        pe_win, pb_win = pe, pb

    # 当前值 = 最新一条
    pe_latest = pe[PE_COL].iloc[-1]
    pb_latest = pb[PB_COL].iloc[-1]
    latest_date = pe[DATE_COL].iloc[-1]

    # 分位计算
    pe_pct = _calc_percentile(pe_win[PE_COL], pe_latest)
    pb_pct = _calc_percentile(pb_win[PB_COL], pb_latest)

    # 温度
    temp = round(pe_pct * 0.5 + pb_pct * 0.5, 2)

    # 状态
    if temp <= TEMPERATURE_LOW:
        status = "低估"
    elif temp >= TEMPERATURE_HIGH:
        status = "高估"
    else:
        status = "中性"

    result.pe_percentile = pe_pct
    result.pb_percentile = pb_pct
    result.temperature = temp
    result.status = status
    result.pe_latest = round(pe_latest, 2)
    result.pb_latest = round(pb_latest, 2)
    result.latest_date = latest_date.strftime("%Y-%m-%d")

    return result


def calculate_all(raws: list[IndexRawData]) -> list[IndexTempResult]:
    """批量计算"""
    return [calculate_single(r) for r in raws]
