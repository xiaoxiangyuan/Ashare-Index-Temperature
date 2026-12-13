"""
板块温度一键采集（GitHub Actions 用）
====================================
遍历 config.SECTOR_REGISTRY 所有指数
  → SectorTempEngine 拉温度
  → 输出 cache_sector.json（前端可直接消费）

exit_code: 0=全部OK  1=部分失败  2=致命

用法:
  python runner_sector.py          # 全量拉
  python runner_sector.py --limit 5  # 只拉前5个（调试）
  python runner_sector.py --mock   # Mock 模式
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

import logging
logger = logging.getLogger("runner_sector")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


def _github_output(key: str, value: str):
    try:
        import os
        gh = os.environ.get("GITHUB_OUTPUT")
        if gh:
            with open(gh, "a", encoding="utf-8") as f:
                f.write(f"{key}={value}\n")
    except Exception:
        pass


def run(use_mock: bool = False, limit: int = 0) -> int:
    from config import SECTOR_REGISTRY, get_sector_config
    from sector_engine import SectorTempEngine

    logger.info("=" * 70)
    logger.info("🌍 全板块温度采集")
    logger.info(f"   注册表: {len(SECTOR_REGISTRY)} 条 → 去重后 {len(set(SECTOR_REGISTRY))} 个指数")
    logger.info(f"   模式: {'MOCK' if use_mock else '真实数据'}")
    logger.info("=" * 70)

    # 去重后的唯一指数
    unique_codes = list(dict.fromkeys(SECTOR_REGISTRY.keys()))
    if limit > 0:
        unique_codes = unique_codes[:limit]

    results: List[Dict[str, Any]] = []
    ok_cnt = 0
    fail_cnt = 0

    for i, code in enumerate(unique_codes, 1):
        cfg = get_sector_config(code)
        logger.info(f"\n[{i}/{len(unique_codes)}] {code} ({cfg.category})")
        try:
            eng = SectorTempEngine(code, window_months=60, use_mock=use_mock)
            r = eng.run()
            if len(r.temperature) == 0:
                fail_cnt += 1
                logger.warning(f"  ❌ 无输出")
                continue

            temp = r.temperature[-1]
            status = "🔥超热" if temp >= 80 else ("🟢定投" if temp <= 30 else "⏳中性")

            # 历史长度
            total_months = len(r.dates)
            is_short = total_months < cfg.min_history_years * 12

            # 数据源类型
            src_type = "估值因子" if any("价格" not in w for w in r.warnings) else "价格兜底"

            rec = {
                "code": code,
                "category": cfg.category,
                "category_cn": {"broad": "宽基", "finance_cycle": "金融周期",
                                "consumer": "消费医药", "growth": "科技成长",
                                "cycle": "强周期"}.get(cfg.category, cfg.category),
                "temperature": round(float(temp), 1),
                "status": status,
                "months": total_months,
                "source": src_type,
                "is_short_history": is_short,
                "warnings": r.warnings,
                "factors": [{"name": f.name, "weight": f.weight} for f in cfg.factors],
                "date": r.dates[-1].strftime("%Y-%m-%d") if len(r.dates) > 0 else None,
            }
            results.append(rec)
            ok_cnt += 1
            logger.info(f"  ✅ temp={temp:.1f}° {status} | {total_months}月 | [{src_type}]")

        except Exception as e:
            fail_cnt += 1
            logger.error(f"  ❌ 异常: {e}")

    # === 输出 JSON ===
    out = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(results),
        "ok": ok_cnt,
        "failed": fail_cnt,
        "indices": results,
    }
    out_path = Path(__file__).parent / "cache_sector.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # === 摘要 ===
    logger.info(f"\n{'='*70}")
    logger.info(f"📊 板块温度摘要")
    logger.info(f"{'='*70}")

    # 按温度排序
    for r in sorted(results, key=lambda x: x["temperature"], reverse=True):
        logger.info(f"  {r['code']:12s} [{r['category_cn']:6s}] {r['temperature']:5.1f}° "
                    f"{r['status']:6s} | {r['months']:3d}月 | [{r['source']}]")

    rc = 0 if fail_cnt == 0 else 1
    _github_output("exit_code", str(rc))
    _github_output("ok", str(ok_cnt))
    _github_output("failed", str(fail_cnt))
    logger.info(f"\n✅ 完成: ok={ok_cnt}, fail={fail_cnt}, exit_code={rc}")
    return rc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 个（调试用）")
    args = p.parse_args()
    sys.exit(run(use_mock=args.mock, limit=args.limit))
