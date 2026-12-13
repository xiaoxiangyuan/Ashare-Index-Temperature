"""
交易策略引擎 —— 基于温度 + 拥挤度 输出仓位建议和买卖信号
=======================================================
输入: composite_temperature (0-100) + crowding_percentile (0-100, None 则降级)
输出: StrategyResult dataclass (可直接 .to_dict() 写入 cache)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class StrategyResult:
    """单个指数的策略输出"""
    suggested_position_max: int = 0      # 建议仓位上限 %
    buy_multiplier: Optional[float] = None  # 定投倍数（左侧定投触发时）
    action_label: str = "观望/网格"        # 核心行动指令标签
    signal_reasons: list[str] = field(default_factory=list)  # 信号原因（给用户看的话）
    golden_pit: bool = False              # 黄金坑标志
    frenzy_alert: bool = False            # 狂热预警标志
    exit_plan: Optional[str] = None       # 止盈计划描述（触发时）
    stale_input: bool = False             # 拥挤度缺失等降级情况


# ------------------------------------------------------------
# 核心函数：输入 (温度, 拥挤度) → 完整策略结果
# ------------------------------------------------------------

def position_cap(temp: float | None) -> int:
    """
    仓位上限分段函数
      Temp <= 20  → 100%
      20 < T <= 40 → 70%
      40 < T <= 60 → 40%
      60 < T <= 80 → 15%
      Temp > 80   → 0%
    """
    if temp is None:
        return 0
    if temp <= 20:  return 100
    if temp <= 40:  return 70
    if temp <= 60:  return 40
    if temp <= 80:  return 15
    return 0


def buy_multiplier(temp: float | None) -> Optional[float]:
    """
    左侧定投倍数 X = (100 - Temp) / 50
    只在 Temp < 30 时启用，保留 1 位小数
    """
    if temp is None or temp >= 30:
        return None
    return round((100 - temp) / 50, 1)


def compute_strategy(
    temperature: Optional[float],
    crowding: Optional[float],
) -> StrategyResult:
    """
    主策略函数。拥挤度为 None 时 → 仅基于温度，crowding 相关信号自动降级。
    """
    r = StrategyResult()
    reasons: list[str] = []

    if temperature is None:
        r.action_label = "观望/网格"
        r.signal_reasons = ["温度数据缺失，暂不给出策略建议"]
        return r

    r.suggested_position_max = position_cap(temperature)

    # ---- 买入信号 ----
    # 左侧定投
    if temperature < 30:
        r.buy_multiplier = buy_multiplier(temperature)
        reasons.append(f"当前温度 {temperature:.0f}°（<30°），启动左侧定投，建议 {r.buy_multiplier} 倍买入")
    # 黄金坑
    crowd_avail = crowding is not None
    if temperature < 25 and crowd_avail and crowding < 20:
        r.golden_pit = True
        reasons.append(f"🔥 黄金坑：温度 {temperature:.0f}° + 拥挤度 {crowding:.0f}%（双低），可加倍买入！")

    # ---- 卖出信号 ----
    if temperature >= 70:
        r.exit_plan = f"进入止盈区，当前温度 {temperature:.0f}°，每升高 5° 建议卖出 10% 仓位"
        reasons.append(r.exit_plan)
    if crowd_avail and temperature > 60 and crowding > 90:
        r.frenzy_alert = True
        reasons.append(f"⚠️ 狂热预警：温度 {temperature:.0f}° + 拥挤度 {crowding:.0f}%（双高），建议大幅减仓/清仓！")

    # ---- 拥挤度缺失的降级提示 ----
    if not crowd_avail:
        r.stale_input = True
        reasons.append("⚠️ 拥挤度暂缺（ETF 换手率接口未获取），卖出信号（狂热预警）暂不触发")
    else:
        reasons.append(f"拥挤度分位: {crowding:.0f}%")

    # ---- 核心行动指令标签 ----
    r.action_label = _action_label_of(
        temperature, crowding,
        r.golden_pit, r.frenzy_alert,
        r.exit_plan, r.buy_multiplier,
    )
    r.signal_reasons = reasons
    return r


def _action_label_of(
    temp, crowding, golden_pit, frenzy_alert, exit_plan, buy_mult
) -> str:
    """把所有信号汇总成一个行动指令标签"""
    # 优先级从高到低：黄金坑 > 狂热 > 止盈 > 定投 > 基础状态
    if golden_pit:
        return "加倍买入"
    if frenzy_alert and exit_plan:
        return "清仓/空仓"
    if frenzy_alert:
        return "减仓"
    if temp is not None and temp >= 75:
        return "清仓/空仓"
    if exit_plan:  # temp >= 70
        return "观望/减仓"
    if buy_mult is not None:
        return "定投/加仓"
    if temp is None:
        return "观望/网格"
    # 中间状态
    if temp <= 40:
        return "持有/网格"
    if temp <= 60:
        return "持有/网格"
    return "观望/减仓"


# ------------------------------------------------------------
# 批量：接收 calculator_plus 的 CompositeIndexResult 列表
#  → 原地注入 strategy 字段（给 cache_writer_plus 用）
# ------------------------------------------------------------

def attach_strategy(results) -> None:
    """
    给每个 CompositeIndexResult 加一个 strategy dict 字段。
    （dataclass 默认没有，但我们给 to_dict 序列化时取出来）
    """
    for r in results:
        temp = r.composite_temperature
        crowd = r.crowding_percentile if r.crowding_status == "OK" else None
        s = compute_strategy(temp, crowd)
        r.strategy = s  # 动态挂载（cache_writer_plus 的 _serialize_one 要取这个）
