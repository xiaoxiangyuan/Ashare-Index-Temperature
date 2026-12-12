"""
阶段2：缓存写入层
=================
把 IndexTempResult 列表序列化为 cache_latest.json。

JSON Schema:
{
  "update_time":     "2026-12-12T15:00:00+08:00",   # ISO8601 带时区
  "update_date":     "2026-12-12",                    # 纯日期（前端展示用）
  "source":          "akshare/legu",                  # 数据源标识
  "window_years":    10,                              # 历史窗口年限
  "count":           5,                               # 指数总数
  "indices": [
    {
      // === 需求核心字段 ===
      "code":           "000300",           // 指数代码
      "name":           "沪深300",          // 指数名称
      "temperature":    40.8,               // 温度 0-100
      "pe_percentile":  61.1,               // PE历史分位 0-100
      "pb_percentile":  20.5,               // PB历史分位 0-100
      "status":         "中性",             // 低估/中性/高估/数据不足/拉取失败
      "latest_date":    "2026-12-11",       // 最新数据日期（更新时间）

      // === 辅助/容错字段 ===
      "pe_latest":          12.58,          // PE当前值
      "pb_latest":          1.31,           // PB当前值
      "sample_years":       21.6,            // 历史样本年限
      "sample_insufficient": false,          // 样本不足标签
      "is_proxy":           false,           // 是否替代口径
      "proxy_note":         "",               // 替代口径说明
      "stale":              false,           // 数据是否陈旧
      "error":              ""                // 错误信息（空=正常）
    },
    ...
  ]
}
"""

import json
import logging
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

from calculator import IndexTempResult
from config import DEFAULT_HISTORY_YEARS

logger = logging.getLogger(__name__)

CACHE_FILE = Path(__file__).parent / "cache_latest.json"

# 北京时间
_TZ_CN = timezone(timedelta(hours=8))


def _serialize_one(r: IndexTempResult) -> dict:
    """把单个计算结果转为 JSON 可序列化 dict"""
    return {
        # 核心字段（需求要求）
        "code":          r.code_cn,
        "name":          r.name_display,
        "temperature":   r.temperature,
        "pe_percentile": r.pe_percentile,
        "pb_percentile": r.pb_percentile,
        "status":        r.status,
        "latest_date":   r.latest_date,

        # 辅助字段
        "pe_latest":          r.pe_latest,
        "pb_latest":          r.pb_latest,
        "sample_years":       r.sample_years,
        "sample_insufficient": r.sample_insufficient,
        "is_proxy":           r.is_proxy,
        "proxy_note":         r.proxy_note,
        "stale":              r.stale,
        "error":              r.error,
    }


def build_cache(results: list[IndexTempResult]) -> dict:
    """组装顶层 cache dict。按温度升序排序（最低估在前）。"""
    sorted_indices = sorted(
        results,
        key=lambda r: r.temperature if r.temperature is not None else 999,
    )
    now = datetime.now(_TZ_CN)

    return {
        "update_time":  now.isoformat(timespec="seconds"),
        "update_date":  now.strftime("%Y-%m-%d"),
        "source":       "akshare/legu",
        "window_years": DEFAULT_HISTORY_YEARS,
        "count":        len(results),
        "indices":      [_serialize_one(r) for r in sorted_indices],
    }


def write_cache(results: list[IndexTempResult], path: Optional[Path] = None) -> Path:
    """写缓存文件，返回实际写入路径"""
    target = path or CACHE_FILE
    payload = build_cache(results)

    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logger.info(f"💾 缓存已写入: {target}  ({payload['count']} 个指数)")
    return target


def read_cache(path: Optional[Path] = None) -> Optional[dict]:
    """读缓存文件（阶段3前端复用），读失败返回 None"""
    target = path or CACHE_FILE
    if not target.exists():
        logger.warning(f"⚠️  缓存文件不存在: {target}")
        return None
    try:
        with open(target, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.error(f"❌ 缓存文件损坏: {target} | {e}")
        return None


def validate_cache(payload: dict) -> list[str]:
    """
    校验 cache dict 完整性，返回错误消息列表（空=通过）。
    阶段2的自检机制。
    """
    errs: list[str] = []

    # 顶层字段
    for key in ("update_time", "update_date", "source", "count", "indices"):
        if key not in payload:
            errs.append(f"缺少顶层字段: {key}")

    indices = payload.get("indices", [])
    if not indices:
        errs.append("indices 为空")
        return errs

    required_ind = ["code", "name", "status"]
    for i, ind in enumerate(indices):
        for key in required_ind:
            if key not in ind:
                errs.append(f"indices[{i}] 缺少字段: {key}")
        # 有温度的必须有分位
        if ind.get("temperature") is not None:
            if ind.get("pe_percentile") is None:
                errs.append(f"indices[{i}]({ind.get('name')}) 有温度但无 PE分位")
            if ind.get("pb_percentile") is None:
                errs.append(f"indices[{i}]({ind.get('name')}) 有温度但无 PB分位")

    return errs
