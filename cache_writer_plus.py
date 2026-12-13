"""
升级 cache_latest.json schema
============================
按用户给定的多维估值结构输出，同时保留旧字段做兼容。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path

from calculator_plus import CompositeIndexResult
from config import DEFAULT_HISTORY_YEARS

logger = logging.getLogger(__name__)

CACHE_FILE = Path(__file__).parent / "cache_latest.json"

_TZ_CN = timezone(timedelta(hours=8))


def _serialize_one(r: CompositeIndexResult) -> dict:
    """升级 schema"""
    return {
        # ===== 用户给定的核心字段 =====
        "code":                   r.code_cn,
        "name":                   r.name_display,
        "composite_temperature":  r.composite_temperature,   # 三元加权
        "temperature":            r.temperature,              # 兼容旧双因子
        "fallback_mode":          r.fallback_mode,            # True=样本不足降级

        "pe_percentile":          r.pe_percentile,
        "pb_percentile":          r.pb_percentile,
        "erp_percentile":         r.erp_percentile,           # 低=股票性价比高

        "current_pe":             r.current_pe,
        "current_pb":             r.current_pb,
        "current_yield_10y":      r.current_yield_10y,       # %
        "current_erp":            r.current_erp,              # 小数

        "pe_std_dev":             r.pe_zscore,               # 偏离均值的标准差倍数
        "pe_mean":                r.pe_mean,
        "pe_std":                 r.pe_std,
        "pb_std_dev":             r.pb_zscore,

        "dividend_yield":         r.dividend_yield,          # 当前 %（暂缺历史分位）
        "crowding_percentile":    r.crowding_percentile,     # 拥挤度（暂缺）

        "status":                 r.status,
        "warnings":               r.warnings,

        # ===== 辅助/容错 =====
        "is_proxy":               r.is_proxy,
        "proxy_note":             r.proxy_note,
        "sample_years":           r.sample_years,
        "sample_insufficient":    r.sample_insufficient,
        "latest_date":            r.latest_date,

        "stale":                  r.stale,
        "error":                  r.error,

        # ===== 策略引擎 =====
        "strategy": {
            "suggested_position_max": getattr(r, "strategy", None).suggested_position_max
                if getattr(r, "strategy", None) else 0,
            "buy_multiplier":        getattr(r, "strategy", None).buy_multiplier
                if getattr(r, "strategy", None) else None,
            "action_label":          getattr(r, "strategy", None).action_label
                if getattr(r, "strategy", None) else "观望/网格",
            "signal_reasons":        getattr(r, "strategy", None).signal_reasons
                if getattr(r, "strategy", None) else [],
            "golden_pit":            getattr(r, "strategy", None).golden_pit
                if getattr(r, "strategy", None) else False,
            "frenzy_alert":          getattr(r, "strategy", None).frenzy_alert
                if getattr(r, "strategy", None) else False,
        },
    }


def build_cache_plus(results: list[CompositeIndexResult]) -> dict:
    """组装顶层 dict（按温度升序）"""
    sorted_indices = sorted(
        results,
        key=lambda r: r.composite_temperature
        if r.composite_temperature is not None
        else 999,
    )
    now = datetime.now(_TZ_CN)
    return {
        "update_time":      now.isoformat(timespec="seconds"),
        "update_date":      now.strftime("%Y-%m-%d"),
        "updated_at":       now.strftime("%Y-%m-%d"),  # 用户要求的字段
        "source":           "akshare/legu",
        "window_years":     DEFAULT_HISTORY_YEARS,
        "upgrade":          "v2.0-multidimensional",
        "description":      "三元加权温度 = PE×40% + PB×40% + ERP×20%",
        "count":            len(results),
        "indices":          [_serialize_one(r) for r in sorted_indices],
    }


def write_cache_plus(results: list[CompositeIndexResult], path: Path | None = None) -> Path:
    target = path or CACHE_FILE
    payload = build_cache_plus(results)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"💾 [v2 schema] 缓存已写入: {target} ({payload['count']} 个指数)")
    return target
