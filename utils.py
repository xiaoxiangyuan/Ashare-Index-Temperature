"""
工程级加固工具 — Retry + 数据校验
==================================
用法:
  from utils import retry, validate_temperature_jump, mark_stale
"""
from __future__ import annotations

import json
import logging
import os
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger("utils")


def retry(max_attempts: int = 3, delay: float = 1.0,
          backoff: float = 2.0, exceptions: tuple = (Exception,)):
    """
    工程级 Retry 装饰器
      - 失败后指数退避（delay → delay*backoff → delay*backoff^2）
      - 超过 max_attempts 抛最后一次异常，由上层 catch 降级
    """
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    wait = delay * (backoff ** (attempt - 1))
                    logger.warning(f"  ↳ {fn.__name__} 第 {attempt}/{max_attempts} 次失败: {e}")
                    if attempt < max_attempts:
                        time.sleep(wait)
                    else:
                        logger.error(f"  ↳ {fn.__name__} 全部重试耗尽: {e}")
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator


# ================================================================
# 温度跳变检测（脏数据防护）
# ================================================================

def validate_temperature_jump(
    today_temp: float | None,
    yesterday_temp: float | None,
    index_name: str,
    threshold: float = 30.0,
) -> tuple[bool, Optional[str]]:
    """
    检测温度日跳变异常
      |today - yesterday| > 30° → 标记脏数据，返回 (False, reason)
      正常返回 (True, None)
    """
    if today_temp is None or yesterday_temp is None:
        return True, None   # None 不算脏（数据源偶尔缺失）
    delta = abs(today_temp - yesterday_temp)
    if delta > threshold:
        reason = (f"⚠️ 【脏数据警告】{index_name}: 温度从 {yesterday_temp:.1f}° → "
                  f"{today_temp:.1f}°（跳变 {delta:.1f}° > {threshold}° 阈值）")
        logger.warning(reason)
        return False, reason
    return True, None


# ================================================================
# Stale 标记 — 读取旧缓存并给所有指数打 stale 标签
# ================================================================

def mark_cache_stale(cache_path: str | Path, reason: str) -> None:
    """
    接口全挂 / 校验失败时，保留旧缓存但把每个指数标记 stale=true
    让前端 UI 爆红提示
    """
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return
    try:
        with open(cache_path, encoding="utf-8") as f:
            payload = json.load(f)
        for ind in payload.get("indices", []):
            ind["stale"] = True
            ind.setdefault("warnings", []).append(
                f"stale: {reason}"
            )
        payload["_stale_note"] = reason
        payload["_stale_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.warning(f"🔴 缓存已标记 stale: {reason}")
    except Exception as e:
        logger.error(f"mark_cache_stale 自身失败: {e}")


def load_cache_safe(cache_path: str | Path) -> Optional[dict]:
    """安全加载缓存，损坏则返回 None"""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"⚠️ 缓存损坏: {e}")
        return None
