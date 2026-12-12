"""
阶段2入口：获取 -> 计算 -> 缓存 -> 校验
运行: python stage2_main.py
"""

import json
import logging
import sys
from pathlib import Path

from fetcher import fetch_all
from calculator import calculate_all
from cache_writer import write_cache, read_cache, validate_cache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stage2")


def main():
    log.info("=" * 60)
    log.info("【阶段2】数据清洗 & 缓存输出")
    log.info("=" * 60)

    # Step 1: 复用阶段1的数据获取 + 计算
    log.info("\n📥 Step 1: 拉取原始数据...")
    raws = fetch_all()

    log.info("\n🧮 Step 2: 计算温度...")
    results = calculate_all(raws)

    # Step 2.5: 容错汇总（阶段4要复用）
    ok_count    = sum(1 for r in results if r.temperature is not None)
    fail_count  = sum(1 for r in results if r.temperature is None)
    stale_count = sum(1 for r in results if r.stale)
    log.info(f"   ✅ 有温度: {ok_count}  ⚠️ 无温度: {fail_count}  🔶 stale: {stale_count}")

    # Step 3: 写缓存
    log.info("\n💾 Step 3: 写入 cache_latest.json ...")
    path = write_cache(results)

    # Step 4: 读回 + 校验（自检）
    log.info("\n🔍 Step 4: 读回校验...")
    payload = read_cache(path)
    if payload is None:
        log.error("   ❌ 读回失败！缓存损坏")
        return 2

    errs = validate_cache(payload)
    if errs:
        log.error(f"   ❌ 校验不通过，共 {len(errs)} 条:")
        for e in errs:
            log.error(f"      - {e}")
        return 3
    log.info(f"   ✅ 校验通过！update_time={payload['update_time']}, count={payload['count']}")

    # Step 5: 打印预览（前3个 index 的精简 JSON）
    log.info("\n📋 Step 5: 缓存内容预览（前3条）:")
    preview = {
        "update_time": payload["update_time"],
        "update_date": payload["update_date"],
        "source":      payload["source"],
        "count":       payload["count"],
        "indices":     payload["indices"][:3],
    }
    print(json.dumps(preview, ensure_ascii=False, indent=2))

    if payload["count"] > 3:
        print(f"  ... 还有 {payload['count'] - 3} 条")

    log.info(f"\n🎉 阶段2完成！文件: {path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
