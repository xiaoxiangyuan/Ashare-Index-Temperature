"""
升级版统一入口 — v2.0 完整维度
============================
python runner_plus.py [-v] [--no-write]
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime

from fetcher import fetch_all
from fetcher_plus import fetch_bond_10y_yield
from calculator_plus import compute_all
from cache_writer_plus import write_cache_plus

import logging

logger = logging.getLogger("runner_plus")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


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
    logger.info("🌡️ A股指数温度 v2.0 完整维度")
    logger.info("   三元加权温度 = PE×40% + PB×40% + ERP×20%")
    logger.info("   + 标准差偏离  + 背离预警  + 股息率  + 拥挤度")
    logger.info("=" * 70)
    t0 = datetime.now()

    # --- Step 1: PE/PB 历史 ---
    logger.info("📥 Step 1: PE/PB 历史 (乐咕乐股)")
    raws = fetch_all()

    # --- Step 2: 10Y 国债收益率 ---
    logger.info("📥 Step 2: 10Y 国债收益率")
    try:
        bond_df = fetch_bond_10y_yield()
    except Exception as e:
        logger.error(f"❌ 国债收益率拉取失败 (致命): {e}")
        return 2

    # --- Step 3: 计算完整多维估值 ---
    logger.info("🧮 Step 3: 完整多维估值计算")
    results = compute_all(raws, bond_df)

    # --- Step 3.5: 策略引擎 ---
    logger.info("🎯 Step 3.5: 交易策略引擎 (仓位建议 + 买卖信号)")
    from strategy import attach_strategy
    attach_strategy(results)
    for r in results:
        s = getattr(r, "strategy", None)
        if s is not None:
            logger.info(f"   {r.name_display:<22} → 仓位上限 {s.suggested_position_max}%  "
                        f"| {s.action_label}"
                        f"{' | 🎯黄金坑' if s.golden_pit else ''}"
                        f"{' | ⚠️狂热预警' if s.frenzy_alert else ''}")

    # --- Step 4: 写缓存 ---
    if write:
        logger.info("💾 Step 4: cache_latest.json (v2 schema)")
        write_cache_plus(results)

    # --- Step 5: 摘要 ---
    elapsed = (datetime.now() - t0).total_seconds()
    ok = [r for r in results if r.composite_temperature is not None]
    fallback = [r for r in results if r.fallback_mode]

    div_ok = sum(1 for r in ok if r.dividend_status == "OK")
    crowd_ok = sum(1 for r in ok if r.crowding_status == "OK")

    logger.info(f"\n{'='*70}")
    logger.info(f"📊 估值摘要 ({elapsed:.1f}s)")
    logger.info(f"   ✅ 三元加权: {len(ok)-len(fallback)}  🔄 降级双因子: {len(fallback)}")
    logger.info(f"   📈 10Y国债: {bond_df['yield_10y_pct'].iloc[-1]:.3f}%")
    logger.info(f"   💰 股息率OK: {div_ok}/{len(ok)}  🎯 拥挤度OK: {crowd_ok}/{len(ok)}")
    logger.info(f"{'='*70}")

    for r in sorted(ok, key=lambda x: x.composite_temperature or 999):
        temp = r.composite_temperature or 0
        parts = []
        # 三元/降级
        if r.fallback_mode:
            parts.append("🔄双因子")
        else:
            parts.append(f"ERP={r.erp_percentile}%")
        # PE 偏离
        if r.pe_zscore is not None:
            parts.append(f"PE {r.pe_zscore:+.2f}σ")
        # 股息率
        if r.dividend_yield is not None:
            parts.append(f"股息={r.dividend_yield}%")
        # 拥挤度
        if r.crowding_percentile is not None:
            parts.append(f"拥挤={r.crowding_percentile}%")
        # 预警
        if r.warnings:
            parts.append(f"⚠ {r.warnings[0][:30]}")

        logger.info(f"  {r.name_display:<22} {temp:5.1f}°  {r.status:>3}  |  {' | '.join(parts)}")

    rc = 0 if len(fallback) == 0 else 1
    _github_actions_output("exit_code", str(rc))
    return rc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--no-write", action="store_true")
    args = p.parse_args()
    sys.exit(run(verbose=args.verbose, write=not args.no_write))
