"""
升级估值框架 v2.0 — 完整维度
============================
✅ 三元加权温度 (PE×40% + PB×40% + ERP×20%)
✅ ERP (股债性价比)
✅ 标准差偏离 (PE 偏离长期均值的 σ 倍数)
✅ 背离预警
✅ 股息率历史分位 (可用即接入)
✅ ETF 换手率 → 拥挤度代理 (可用即接入)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from calculator import (
    _calc_percentile,
    _estimate_sample_years,
    _apply_window,
    PE_COL, PB_COL, DATE_COL,
)
from config import (
    TEMPERATURE_HIGH, TEMPERATURE_LOW,
    MIN_HISTORY_YEARS, DEFAULT_HISTORY_YEARS,
    INDICES,
)
from fetcher import IndexRawData
from fetcher_plus import (
    fetch_bond_10y_yield,
    fetch_dividend_yield,
    fetch_etf_turnover,
)

logger = logging.getLogger(__name__)

TEMP_WEIGHT_PE   = 0.40
TEMP_WEIGHT_PB   = 0.40
TEMP_WEIGHT_ERP  = 0.20


# ---------------------------------------------------------------------------
# 结果数据类
# ---------------------------------------------------------------------------

@dataclass
class CompositeIndexResult:
    """多维升级估值结果"""
    # 基本
    code_cn: str
    name_display: str
    is_proxy: bool
    proxy_note: str

    # 三元加权温度
    composite_temperature: Optional[float] = None
    fallback_mode: bool = False
    temperature: Optional[float] = None   # 兼容旧双因子
    status: str = "数据不足"

    # 原始分位
    pe_percentile: Optional[float] = None
    pb_percentile: Optional[float] = None
    erp_percentile: Optional[float] = None

    # ERP
    current_erp: Optional[float] = None
    current_pe: Optional[float] = None
    current_pb: Optional[float] = None
    current_yield_10y: Optional[float] = None

    # 标准差偏离
    pe_zscore: Optional[float] = None
    pb_zscore: Optional[float] = None
    pe_mean: Optional[float] = None
    pe_std: Optional[float] = None

    # 股息率（可用即接入，不可用则 None 降级）
    dividend_yield: Optional[float] = None       # 当前值 %
    dividend_pct: Optional[float] = None          # 历史分位 %
    dividend_status: str = "N/A"                   # OK / 缺失 / 接口异常

    # 拥挤度（ETF 换手率代理）
    crowding_percentile: Optional[float] = None   # 高=拥挤
    crowding_status: str = "N/A"                   # OK / 缺失 / 接口异常

    # 背离预警
    warnings: list[str] = field(default_factory=list)

    # 元信息
    sample_years: float = 0.0
    sample_insufficient: bool = True
    latest_date: Optional[str] = None
    stale: bool = False
    error: str = ""


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _compute_erp(pe_latest: float, bond_yield_decimal: float) -> float:
    if pe_latest <= 0 or bond_yield_decimal <= 0:
        return float("nan")
    return (1.0 / pe_latest) - bond_yield_decimal


def _compute_std_deviation(series: pd.Series, current_val: float) -> tuple:
    if len(series) < 10:
        return float("nan"), float("nan"), float("nan")
    mean = float(series.mean())
    std  = float(series.std(ddof=0))
    if std == 0:
        return mean, std, float("nan")
    zscore = (current_val - mean) / std
    return round(mean, 4), round(std, 4), round(zscore, 2)


def _compute_deviation_warnings(temp, pe_z, pb_z) -> list[str]:
    warnings = []
    if temp is None or pe_z is None:
        return warnings
    if TEMPERATURE_LOW < temp < TEMPERATURE_HIGH:
        if pe_z <= -1.0:
            warnings.append("背离提示: 温度中性但 PE 处于绝对低位 (-1σ)")
        elif pe_z >= 1.0:
            warnings.append("背离提示: 温度中性但 PE 处于绝对高位 (+1σ)")
    if temp >= TEMPERATURE_HIGH and pe_z < 0.5:
        warnings.append("背离提示: 温度高估但 PE 水位不极端，可能是相对估值问题")
    if temp <= TEMPERATURE_LOW and pe_z > -0.5:
        warnings.append("背离提示: 温度低估但 PE 水位不极端，可能是相对估值问题")
    return warnings


def _status_of(temp):
    if temp is None:
        return "数据不足"
    if temp <= TEMPERATURE_LOW:
        return "低估"
    if temp >= TEMPERATURE_HIGH:
        return "高估"
    return "中性"


def _build_erp_history(pe_df: pd.DataFrame, bond_df: pd.DataFrame) -> Optional[pd.Series]:
    """把月频 PE 向后对齐到日频国债，构造近似日频 ERP 序列"""
    try:
        bond_sorted = bond_df.sort_values("date").reset_index(drop=True)
        pe_sorted = pe_df.sort_values(DATE_COL).reset_index(drop=True)
        merged = pd.merge_asof(
            bond_sorted.rename(columns={"date": DATE_COL}),
            pe_sorted[[DATE_COL, PE_COL]],
            on=DATE_COL, direction="backward",
        ).dropna(subset=[PE_COL])
        merged["erp"] = 1.0 / merged[PE_COL] - merged["yield_10y_pct"] / 100.0

        # 截取窗口
        if len(merged) > 252 * DEFAULT_HISTORY_YEARS:
            cutoff = merged[DATE_COL].max() - pd.Timedelta(days=DEFAULT_HISTORY_YEARS * 365)
            merged = merged[merged[DATE_COL] >= cutoff]
        return merged["erp"]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 主计算
# ---------------------------------------------------------------------------

def compute_composite(
    raw: IndexRawData,
    bond_df: pd.DataFrame,
    div_df: Optional[pd.DataFrame] = None,
    turnover_df: Optional[pd.DataFrame] = None,
) -> CompositeIndexResult:
    """
    计算单个指数的完整多维估值
    div_df=None / turnover_df=None → 对应维度自动降级为 N/A
    """

    r = CompositeIndexResult(
        code_cn=raw.code_cn,
        name_display=raw.name_display,
        is_proxy=raw.is_proxy,
        proxy_note=raw.proxy_note,
    )

    # --- 基础 ---
    if not raw.is_ok:
        r.status = "拉取失败"
        r.error = raw.error or "PE/PB 拉取失败"
        r.stale = True
        return r

    pe = raw.pe_df.copy().sort_values(DATE_COL).reset_index(drop=True)
    pb = raw.pb_df.copy().sort_values(DATE_COL).reset_index(drop=True)
    r.latest_date = str(pe[DATE_COL].iloc[-1].date())
    r.sample_years = _estimate_sample_years(pe)
    r.sample_insufficient = r.sample_years < MIN_HISTORY_YEARS
    r.current_pe = round(float(pe[PE_COL].iloc[-1]), 2)
    r.current_pb = round(float(pb[PB_COL].iloc[-1]), 2)

    # --- PE/PB 历史窗口 ---
    pe_win = _apply_window(pe, DEFAULT_HISTORY_YEARS) if r.sample_years > DEFAULT_HISTORY_YEARS else pe
    pb_win = _apply_window(pb, DEFAULT_HISTORY_YEARS) if r.sample_years > DEFAULT_HISTORY_YEARS else pb

    r.pe_percentile = round(_calc_percentile(pe_win[PE_COL], r.current_pe), 2)
    r.pb_percentile = round(_calc_percentile(pb_win[PB_COL], r.current_pb), 2)

    # --- 标准差偏离 ---
    r.pe_mean, r.pe_std, r.pe_zscore = _compute_std_deviation(pe[PE_COL], r.current_pe)
    _, _, r.pb_zscore = _compute_std_deviation(pb[PB_COL], r.current_pb)

    # --- 旧温度（双因子兼容）---
    r.temperature = round(r.pe_percentile * 0.5 + r.pb_percentile * 0.5, 2)

    # --- ERP ---
    r.current_yield_10y = round(float(bond_df["yield_10y_pct"].iloc[-1]), 3)
    r.current_erp = round(_compute_erp(r.current_pe, r.current_yield_10y / 100.0), 4)
    erp_series = _build_erp_history(pe, bond_df)
    if erp_series is not None and len(erp_series) >= 100:
        r.erp_percentile = round(_calc_percentile(erp_series, r.current_erp), 2)

    # --- 三元加权 or 降级 ---
    can_composite = (
        not r.sample_insufficient
        and r.sample_years >= DEFAULT_HISTORY_YEARS
        and r.erp_percentile is not None
    )
    if can_composite:
        r.composite_temperature = round(
            r.pe_percentile * TEMP_WEIGHT_PE
          + r.pb_percentile * TEMP_WEIGHT_PB
          + r.erp_percentile * TEMP_WEIGHT_ERP, 2)
        r.status = _status_of(r.composite_temperature)
    else:
        r.composite_temperature = r.temperature
        r.fallback_mode = True
        r.status = _status_of(r.temperature)

    # --- 股息率 ---
    if div_df is not None and len(div_df) >= 50:
        div_win = div_df
        if len(div_win) > 252 * DEFAULT_HISTORY_YEARS:
            div_win = div_win.tail(int(252 * DEFAULT_HISTORY_YEARS))
        current_div = float(div_df["dividend_yield_pct"].iloc[-1])
        r.dividend_yield = round(current_div, 2)
        r.dividend_pct = round(_calc_percentile(div_win["dividend_yield_pct"], current_div), 2)
        r.dividend_status = "OK"
    else:
        r.dividend_status = "N/A"

    # --- 拥挤度 (ETF 换手率代理) ---
    if turnover_df is not None and len(turnover_df) >= 200:
        turn_win = turnover_df
        if len(turn_win) > 252 * DEFAULT_HISTORY_YEARS:
            turn_win = turn_win.tail(int(252 * DEFAULT_HISTORY_YEARS))
        current_turn = float(turnover_df["turnover_pct"].iloc[-1])
        r.crowding_percentile = round(_calc_percentile(turn_win["turnover_pct"], current_turn), 2)
        r.crowding_status = "OK"
    else:
        r.crowding_status = "N/A"

    # --- 背离预警 ---
    r.warnings = _compute_deviation_warnings(r.composite_temperature, r.pe_zscore, r.pb_zscore)

    # --- 拥挤度条件预警 ---
    if r.composite_temperature is not None and r.crowding_percentile is not None:
        if r.composite_temperature <= TEMPERATURE_LOW and r.crowding_percentile <= 20:
            r.warnings.append("🟢 安全区: 估值低 + 拥挤度极低 → 配置舒适区")
        elif r.crowding_percentile >= 90 and r.composite_temperature >= 50:
            r.warnings.append("🔴 风险预警: 拥挤度极高 + 估值不低 → 警惕情绪过热")

    return r


def compute_all(
    raws: list[IndexRawData],
    bond_df: pd.DataFrame,
) -> list[CompositeIndexResult]:
    """
    批量计算 + 辅助维度接入
    股息率和拥挤度逐个 try-except，失败即降级 N/A
    """
    # 先批量拉辅助数据
    div_map: dict[str, Optional[pd.DataFrame]] = {}
    turn_map: dict[str, Optional[pd.DataFrame]] = {}

    from config import INDICES
    for idx_cfg in INDICES:
        code = idx_cfg["code_cn"]
        gxl_name = idx_cfg.get("gxl_akshare")
        etf_code = idx_cfg.get("etf_code")

        if gxl_name:
            div_map[code] = fetch_dividend_yield(gxl_name)
        if etf_code:
            turn_map[code] = fetch_etf_turnover(etf_code)

    results = []
    for raw in raws:
        r = compute_composite(
            raw, bond_df,
            div_df=div_map.get(raw.code_cn),
            turnover_df=turn_map.get(raw.code_cn),
        )
        results.append(r)
    return results
