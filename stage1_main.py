"""
阶段1入口：获取数据 + 计算温度 + 打印结果
运行: python stage1_main.py
"""

import logging
import sys

from fetcher import fetch_all
from calculator import calculate_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stage1")


def main():
    log.info("=" * 60)
    log.info("【阶段1】获取 A股宽基指数 PE/PB 历史分位 & 计算温度")
    log.info("=" * 60)

    # Step 1: 拉数据
    raws = fetch_all()

    # Step 2: 计算
    results = calculate_all(raws)

    # Step 3: 打印表格结果
    print("\n" + "=" * 90)
    print(f"{'指数名称':<25} {'代码':>6} {'温度':>6} {'PE分位':>7} {'PB分位':>7} {'状态':>4}  "
          f"{'PE当前':>7} {'PB当前':>7} {'样本年':>6} {'最新日期':>12} 备注")
    print("-" * 90)

    # 按温度排序：最低估的在前
    sorted_results = sorted(
        results,
        key=lambda r: r.temperature if r.temperature is not None else 999,
    )

    for r in sorted_results:
        temp_str = f"{r.temperature:>5.1f}" if r.temperature is not None else "  -  "
        pe_pct = f"{r.pe_percentile:>6.1f}" if r.pe_percentile is not None else "    -"
        pb_pct = f"{r.pb_percentile:>6.1f}" if r.pb_percentile is not None else "    -"
        pe_val = f"{r.pe_latest:>6.2f}" if r.pe_latest is not None else "     -"
        pb_val = f"{r.pb_latest:>6.2f}" if r.pb_latest is not None else "     -"
        note_bits = []
        if r.is_proxy:
            note_bits.append("替代口径")
        if r.sample_insufficient:
            note_bits.append("样本不足")
        if r.stale:
            note_bits.append("stale")
        if r.error:
            note_bits.append(f"❌ {r.error[:30]}")
        note = " | ".join(note_bits)

        print(f"{r.name_display:<25} {r.code_cn:>6} {temp_str}°  {pe_pct}  {pb_pct}  {r.status:>4}  "
              f"{pe_val}  {pb_val}  {r.sample_years:>5.1f}  {r.latest_date or '-':>12}  {note}")

    print("=" * 90)

    # 汇总：成功 / 失败
    ok = [r for r in results if r.status not in ("拉取失败", "数据不足")]
    fail = [r for r in results if r.status in ("拉取失败", "数据不足")]
    log.info(f"✅ 成功: {len(ok)}, ⚠️ 失败/不足: {len(fail)}")
    for r in fail:
        log.warning(f"  - {r.name_display}: {r.status} | {r.error}")

    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
