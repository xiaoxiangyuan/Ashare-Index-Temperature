"""
升级版统一入口 — v2.0 完整维度（工程级加固版）
===============================================
python runner_plus.py [-v] [--no-write]

✅ 加固项:
  - Retry 3 次（指数退避）
  - 温度跳变脏数据检测（>30° 中断）
  - 全挂时 mark_cache_stale() 保留旧数据 + stale 标记
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

from fetcher import fetch_all
from fetcher_plus import fetch_bond_10y_yield
from calculator_plus import compute_all
from cache_writer_plus import write_cache_plus

from utils import (
    retry, validate_temperature_jump,
    mark_cache_stale, load_cache_safe,
)

import logging

logger = logging.getLogger("runner_plus")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

CACHE_PATH = Path(__file__).parent / "cache_latest.json"


# ============================================================
# 加固: 给关键网络调用加 Retry
# ============================================================

@retry(max_attempts=3, delay=1.0, backoff=2.0)
def _safe_fetch_all():
    return fetch_all()


@retry(max_attempts=3, delay=1.5, backoff=2.0)
def _safe_fetch_bond():
    return fetch_bond_10y_yield()


def _github_actions_output(key: str, value: str):
    try:
        import os
        gh = os.environ.get("GITHUB_OUTPUT")
        if gh:
            with open(gh, "a", encoding="utf-8") as f:
                f.write(f"{key}={value}\n")
    except Exception:
        pass


def run(verbose: bool = False, write: bool = True) -> int:
    logger.info("=" * 70)
    logger.info("🌡️ A股指数温度 v2.0 完整维度（加固版: Retry + 脏数据检测 + stale）")
    logger.info("=" * 70)
    t0 = datetime.now()

    # --- Step 0: 读取昨日缓存（用于跳变检测） ---
    old_payload = load_cache_safe(CACHE_PATH)
    old_temps: dict[str, float] = {}
    if old_payload:
        for ind in old_payload.get("indices", []):
            code = ind.get("code") or ind.get("symbol")
            temp = ind.get("composite_temperature")
            if code and temp is not None:
                old_temps[code] = float(temp)
        logger.info(f"📂 旧缓存加载: {len(old_temps)} 个指数温度")

    # --- Step 1: PE/PB 历史（带 Retry）---
    logger.info("📥 Step 1: PE/PB 历史 (乐咕乐股) [Retry×3]")
    try:
        raws = _safe_fetch_all()
    except Exception as e:
        logger.error(f"❌ PE/PB 拉取全部 Retry 耗尽: {e}")
        if old_payload:
            mark_cache_stale(CACHE_PATH, f"PE/PB fetch 全部 Retry 耗尽: {e}")
            return 1
        return 2

    # --- Step 2: 10Y 国债收益率（带 Retry）---
    logger.info("📥 Step 2: 10Y 国债收益率 [Retry×3]")
    try:
        bond_df = _safe_fetch_bond()
    except Exception as e:
        logger.error(f"❌ 国债收益率 Retry 耗尽 (致命): {e}")
        if old_payload:
            mark_cache_stale(CACHE_PATH, f"bond yield fetch failed: {e}")
            return 1
        return 2

    # --- Step 3: 计算完整多维估值 ---
    logger.info("🧮 Step 3: 完整多维估值计算")
    results = compute_all(raws, bond_df)

    # === Fix 4 核心: 温度跳变校验 ===
    dirty_flags: list[str] = []
    for r in results:
        temp = r.composite_temperature
        code = getattr(r, "symbol", None) or getattr(r, "index_code", None)
        if code and code in old_temps:
            ok, reason = validate_temperature_jump(
                today_temp=temp, yesterday_temp=old_temps[code],
                index_name=getattr(r, "name_display", code), threshold=30.0,
            )
            if not ok:
                dirty_flags.append(code)
                logger.warning(f"  🛑 脏数据 → {reason}")

    if dirty_flags:
        logger.error(f"❌ 检测到 {len(dirty_flags)} 个指数温度跳变 > 30° — 中断更新")
        logger.error(f"   异常指数: {', '.join(dirty_flags)}")
        if write and old_payload:
            mark_cache_stale(CACHE_PATH, f"温度跳变脏数据: {','.join(dirty_flags)}")
        return 1   # 保持旧缓存 + stale 标记

    # --- Step 3.5: 策略引擎 ---
    logger.info("🎯 Step 3.5: 交易策略引擎")
    from strategy import attach_strategy
    attach_strategy(results)
    for r in results:
        s = getattr(r, "strategy", None)
        if s is not None:
            logger.info(f"   {r.name_display:<22} → cap={s.suggested_position_max}% | {s.action_label}")

    # --- Step 4: 写缓存 ---
    if write:
        logger.info("💾 Step 4: cache_latest.json")
        write_cache_plus(results)

    # --- Step 5: 摘要 ---
    elapsed = (datetime.now() - t0).total_seconds()
    ok = [r for r in results if r.composite_temperature is not None]
    fallback = [r for r in results if r.fallback_mode]

    logger.info(f"\n{'='*70}")
    logger.info(f"📊 估值摘要 ({elapsed:.1f}s)")
    logger.info(f"{'='*70}")

    for r in sorted(ok, key=lambda x: x.composite_temperature or 999):
        temp = r.composite_temperature or 0
        logger.info(f"  {r.name_display:<22} {temp:5.1f}°  {r.status:>3}")

    rc = 0
    _github_actions_output("exit_code", str(rc))
    return rc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--no-write", action="store_true")
    args = p.parse_args()
    sys.exit(run(verbose=args.verbose, write=not args.no_write))
