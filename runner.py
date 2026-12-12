"""
统一运行入口 — 阶段1→2→3 的完整链路
====================================
一次运行：拉数据 → 计算温度 → 写 cache_latest.json → 打印摘要
单指数失败 → 只该指数 stale=true，其他正常
整体失败   → 保留旧 cache_latest.json，返回非零退出码

GitHub Actions 直接调: python runner.py
本地也可以: python runner.py --verbose

退出码:
  0 = 全部成功
  1 = 部分指数 stale/失败（但缓存已更新，可降级展示）
  2 = 整体致命失败（缓存未更新，保留旧文件）
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

# 让 config.py 定义一个根目录常量
import config as _cfg
from fetcher import fetch_all
from calculator import calculate_all, IndexTempResult
from cache_writer import write_cache, read_cache, validate_cache

ROOT = Path(__file__).parent
CACHE_PATH = ROOT / "cache_latest.json"


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def _print_summary(results: list[IndexTempResult], elapsed: float) -> None:
    """控制台人类可读摘要"""
    ok = [r for r in results if r.temperature is not None]
    stale = [r for r in results if r.stale]
    fail = [r for r in results if r.temperature is None]

    print("\n" + "=" * 70)
    print(f"📊 执行摘要  ({elapsed:.1f}s)")
    print("=" * 70)
    print(f"  ✅ 成功: {len(ok)}    🔶 stale: {len(stale)}    ❌ 失败: {len(fail)}")

    if fail:
        print("\n  ❌ 失败详情:")
        for r in fail:
            print(f"    - {r.name_display}: {r.error or r.status}")

    if stale and not fail:
        print("\n  🔶 stale 详情（旧数据沿用，不崩整体）:")
        for r in stale:
            print(f"    - {r.name_display}: {r.error}")

    # 温度排序 Top/Bottom
    if ok:
        sorted_ok = sorted(ok, key=lambda r: r.temperature)
        low = sorted_ok[:3]
        high = sorted_ok[-3:][::-1]
        print("\n  🟢 最低估 Top3:")
        for r in low:
            print(f"    {r.temperature:5.1f}°  {r.name_display}  ({r.status})")
        print("\n  🔴 最高估 Top3:")
        for r in high:
            print(f"    {r.temperature:5.1f}°  {r.name_display}  ({r.status})")

    print("=" * 70)


def _github_actions_output(key: str, value: str) -> None:
    """GitHub Actions set-output（兼容新的 GITHUB_OUTPUT 机制）"""
    import os
    gh_output = os.environ.get("GITHUB_OUTPUT")
    if gh_output:
        try:
            with open(gh_output, "a", encoding="utf-8") as f:
                f.write(f"{key}={value}\n")
        except Exception:
            pass


def run(verbose: bool = False, write: bool = True) -> int:
    """完整链路，返回退出码"""
    _setup_logging(verbose)
    log = logging.getLogger("runner")
    t0 = datetime.now()

    log.info("=" * 60)
    log.info("【A股指数温度】完整运行")
    log.info(f"开始时间: {t0.isoformat(timespec='seconds')}")
    log.info("=" * 60)

    # --- Step 1: 拉取 ---
    try:
        raws = fetch_all()
    except Exception as e:
        # 致命：整个拉取层炸了（网络断/akshare 全挂）
        log.error(f"❌ 致命失败：fetch_all 崩溃: {e}")
        log.error(traceback.format_exc())
        # 保留旧缓存
        log.warning(f"已保留旧缓存 {CACHE_PATH}")
        return 2

    # --- Step 2: 计算 ---
    try:
        results = calculate_all(raws)
    except Exception as e:
        log.error(f"❌ 致命失败：calculate_all 崩溃: {e}")
        log.error(traceback.format_exc())
        return 2

    # --- Step 3: 容错判断 ---
    # 如果"所有指数都失败"，标记整体 stale，保留旧缓存
    ok_count = sum(1 for r in results if r.temperature is not None)
    if ok_count == 0:
        log.error("❌ 所有指数都计算失败！保留旧缓存 + 生成 fallback 空缓存")
        # 写一个带 stale 标记的空缓存，前端会识别
        fallback_payload = {
            "update_time":  datetime.now().astimezone().isoformat(timespec="seconds"),
            "update_date":  datetime.now().strftime("%Y-%m-%d"),
            "source":       "akshare/legu",
            "window_years": _cfg.DEFAULT_HISTORY_YEARS,
            "count":        0,
            "indices":      [],
            "global_stale": True,
            "global_error": "所有指数拉取/计算失败，保留旧缓存",
        }
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(fallback_payload, f, ensure_ascii=False, indent=2)
        return 2

    # --- Step 4: 写缓存（部分成功也写） ---
    if write:
        try:
            path = write_cache(results, CACHE_PATH)
            # 读回校验
            payload = read_cache(path)
            if payload is None:
                log.error("❌ 写入后读回失败！缓存损坏")
                return 2
            errs = validate_cache(payload)
            if errs:
                log.error(f"❌ 校验不通过: {errs}")
                return 2
            log.info(f"✅ 缓存已更新: {path}")
        except Exception as e:
            log.error(f"❌ 写缓存崩溃: {e}")
            log.error(traceback.format_exc())
            return 2

    # --- Step 5: 摘要 ---
    elapsed = (datetime.now() - t0).total_seconds()
    _print_summary(results, elapsed)

    # 退出码
    has_stale = any(r.stale for r in results)
    has_fail  = any(r.temperature is None for r in results)
    if has_stale or has_fail:
        log.warning("⚠️  部分指数 stale/失败（退出码=1）")
        return 1
    log.info("✅ 全部成功（退出码=0）")
    return 0


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="A股指数温度 完整运行入口")
    p.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    p.add_argument("--no-write", action="store_true", help="只跑计算不写缓存（调试用）")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    rc = run(verbose=args.verbose, write=not args.no_write)
    # GitHub Actions set-output：让后续 step 根据 exit_code 决定要不要 commit
    _github_actions_output("exit_code", str(rc))
    sys.exit(rc)
