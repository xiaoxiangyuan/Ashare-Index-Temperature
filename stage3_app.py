"""
v2.0 Streamlit 前端 — 多维估值仪表盘
====================================
运行: streamlit run stage3_app.py
数据源: cache_latest.json (v2 schema)
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="A股指数温度表 v2.0",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CACHE_PATH = Path(__file__).parent / "cache_latest.json"
CACHE_SECTOR_PATH = Path(__file__).parent / "cache_sector.json"

COLOR_MAP = {"低估": "#22c55e", "中性": "#f59e0b", "高估": "#ef4444",
             "数据不足": "#6b7280", "拉取失败": "#6b7280"}
STATUS_ICON = {"低估": "🟢", "中性": "🟡", "高估": "🔴",
               "数据不足": "⚪", "拉取失败": "❌"}

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# 数据层
# ------------------------------------------------------------

@st.cache_data(ttl=60)
def load_cache(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"缓存读取失败: {e}")
        return None


@st.cache_data(ttl=60)
def load_sector_cache(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"板块缓存读取失败: {e}")
        return None


def trigger_refresh():
    from runner_plus import run as run_v2
    rc = run_v2(verbose=False, write=True)
    st.cache_data.clear()
    return load_cache(str(CACHE_PATH))


def trigger_sector_refresh():
    from runner_sector import run as run_sector
    rc = run_sector()
    st.cache_data.clear()
    return load_sector_cache(str(CACHE_SECTOR_PATH))


# ------------------------------------------------------------
# 小组件：温度计条
# ------------------------------------------------------------

def _thermometer_bar(temp: float | None, color: str) -> str:
    if temp is None:
        return ""
    pct = max(0, min(100, temp))
    return f"""
    <div style="position:relative; height:22px; background:#e5e7eb; border-radius:11px; overflow:hidden;">
      <div style="width:{pct}%; height:100%; background:{color}; border-radius:11px; transition:width .6s;"></div>
      <div style="position:absolute; inset:0; display:flex; align-items:center; justify-content:space-between;
                  padding:0 10px; font-size:11px; color:#374151; font-weight:500;">
        <span>0</span><span>{temp:.1f}°</span><span>100</span>
      </div>
    </div>"""


def _mini_bar(label: str, pct: float | None, color: str = "#3b82f6",
              note: str = "", negative: bool = False) -> str:
    """小分位条（ERP 支持反向）"""
    if pct is None:
        val_str = "N/A"
        bar_html = ""
    else:
        val_str = f"{pct:.1f}%"
        direction = "(越低=越优)" if negative else ""
        bar_html = f"""
        <div style="height:6px; background:#f3f4f6; border-radius:3px; margin-top:3px;">
          <div style="width:{pct}%; height:100%; background:{color}; border-radius:3px;"></div>
        </div>"""
        note = f" <span style='font-size:10px; color:#9ca3af;'>{direction}{note}</span>"
    return f"""
    <div style="font-size:12px; color:#4b5563; margin:4px 0;">
      <b>{label}</b>: <span style="font-weight:600;">{val_str}</span>{note}
      {bar_html}
    </div>"""


def _zscore_pill(label: str, z: float | None) -> str:
    """标准差偏离小 pill"""
    if z is None:
        color = "#d1d5db"
        text = "N/A"
    elif z <= -1.0:
        color = "#dcfce7"  # 绿色底（低 PE）
        text = f"{label} {z:+.2f}σ"
    elif z >= 1.0:
        color = "#fee2e2"  # 红色底（高 PE）
        text = f"{label} {z:+.2f}σ"
    else:
        color = "#e0e7ff"  # 蓝色底（中性）
        text = f"{label} {z:+.2f}σ"
    return f'<span style="background:{color}; padding:2px 10px; border-radius:10px; font-size:11px; color:#374151;">{text}</span>'


def _section_zone_color(temp: float | None, crowd: float | None) -> tuple[str, str]:
    """
    条件区域：
      - 估值低(≤25) + 拥挤低(≤20) → 🟢 安全区
      - 估值不低(≥50) + 拥挤高(≥90) → 🔴 风险区
      - 其他 → 🟡 中性
    """
    if temp is None:
        return "#6b7280", "⚪ 数据不足"
    if crowd is not None and temp <= 25 and crowd <= 20:
        return "#22c55e", "🟢 安全区（估值低 + 拥挤低）"
    if crowd is not None and temp >= 50 and crowd >= 90:
        return "#ef4444", "🔴 风险区（估值不低 + 拥挤高）"
    if crowd is None:
        if temp <= 25: return "#22c55e", "🟢 低估"
        if temp >= 75: return "#ef4444", "🔴 高估"
        return "#f59e0b", "🟡 中性（拥挤度待确认）"
    if temp <= 25: return "#22c55e", "🟢 低估"
    if temp >= 75: return "#ef4444", "🔴 高估"
    return "#f59e0b", "🟡 中性"


# ------------------------------------------------------------
# 策略板块渲染（独立函数，方便单独修改）
# ------------------------------------------------------------

def _render_strategy_block(ind: dict) -> str:
    """
    从 ind.get("strategy", {}) 取策略字段 → 渲染策略+仓位板块
    即使 strategy 缺失 / action_label 为默认值，也显示出来保证 UI 一致
    """
    strat = ind.get("strategy", {}) or {}
    position_max = strat.get("suggested_position_max", 0)
    action_label = strat.get("action_label", "观望/网格")
    buy_mult     = strat.get("buy_multiplier")
    golden_pit   = strat.get("golden_pit", False)
    frenzy       = strat.get("frenzy_alert", False)
    reasons      = strat.get("signal_reasons", [])

    # 仓位进度条（按 0-100 着色）
    if position_max >= 70:   pos_color = "#22c55e"   # 绿：高仓位
    elif position_max >= 40: pos_color = "#f59e0b"   # 黄
    elif position_max >= 15: pos_color = "#f97316"   # 橙
    else:                    pos_color = "#ef4444"   # 红：空仓

    # 行动标签颜色
    if golden_pit:          act_color, act_bg = "#15803d", "#dcfce7"
    elif frenzy:            act_color, act_bg = "#b91c1c", "#fee2e2"
    elif action_label in ("定投/加仓", "加倍买入"):
                            act_color, act_bg = "#15803d", "#dcfce7"
    elif action_label in ("清仓/空仓", "观望/减仓"):
                            act_color, act_bg = "#b45309", "#fef3c7"
    else:                   act_color, act_bg = "#374151", "#f3f4f6"

    # 信号原因列表（用 div 而不是 ul/li，避免 Streamlit markdown 泄露标签）
    import html as _html
    reasons_html = "".join(
        f'<div style="font-size:11px; color:#4b5563; margin:2px 0; padding-left:4px;">▸ {_html.escape(r)}</div>'
        for r in reasons
    )
    if not reasons_html:
        reasons_html = '<div style="font-size:11px; color:#9ca3af;">暂无信号</div>'

    # 黄金坑 / 狂热大徽章
    alert_badges = ""
    if golden_pit:
        alert_badges += '<span style="background:#16a34a; color:white; padding:3px 10px; border-radius:10px; font-size:11px; font-weight:600; margin-right:4px;">🎯 黄金坑！</span>'
    if frenzy:
        alert_badges += '<span style="background:#dc2626; color:white; padding:3px 10px; border-radius:10px; font-size:11px; font-weight:600; margin-right:4px;">⚠️ 狂热预警</span>'

    # 定投倍数 / 止盈计划
    extra_html = ""
    if buy_mult is not None:
        extra_html += f'<div style="font-size:11px; color:#15803d; font-weight:600; margin-top:4px;">📈 定投倍数: {buy_mult}x</div>'

    block = f"""
    <div style="
      background:linear-gradient(135deg, #f8fafc 0%, #ffffff 100%);
      border:1px solid #e5e7eb; border-radius:10px; padding:12px 14px;
      margin-top:12px;">

      <!-- 标题栏 -->
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
        <div style="font-size:12px; font-weight:600; color:#374151;">🎯 策略与仓位</div>
        {alert_badges}
      </div>

      <!-- 仓位进度条 + 行动标签 -->
      <div style="display:grid; grid-template-columns:120px 1fr; gap:12px; align-items:center;">
        <!-- 仓位条 -->
        <div>
          <div style="font-size:10px; color:#6b7280;">建议仓位上限</div>
          <div style="position:relative; height:28px; background:#e5e7eb; border-radius:14px; overflow:hidden; margin-top:3px;">
            <div style="width:{position_max}%; height:100%; background:{pos_color}; border-radius:14px; transition:width .5s;"></div>
            <div style="position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
                        font-size:13px; font-weight:700; color:#ffffff; text-shadow:0 1px 2px rgba(0,0,0,.2);">
              {position_max}%
            </div>
          </div>
        </div>
        <!-- 行动指令 -->
        <div>
          <div style="font-size:10px; color:#6b7280;">核心行动指令</div>
          <div style="background:{act_bg}; color:{act_color}; padding:6px 12px; border-radius:8px;
                      font-size:15px; font-weight:700; margin-top:3px; display:inline-block;">
            {action_label}
          </div>
          {extra_html}
        </div>
      </div>

      <!-- 信号原因 -->
      <div style="margin-top:10px;">
        <div style="font-size:10px; color:#6b7280; margin-bottom:2px;">为什么给出这个建议：</div>
        <div>{reasons_html}</div>
      </div>
    </div>"""
    return block


def _render_strategy_block_placeholder() -> str:
    """策略未启用时的占位块（v1 旧 schema 降级）"""
    return f"""
    <div style="background:#f3f4f6; border-radius:10px; padding:12px 14px; margin-top:12px;
                font-size:12px; color:#9ca3af; text-align:center;">
      🔒 策略引擎未启用<br>
      <span style="font-size:10px;">请先运行 python runner_plus.py 生成 v2 schema</span>
    </div>"""


# ------------------------------------------------------------
# 多维卡片渲染（已加策略板块）
# ------------------------------------------------------------

def render_index_card(ind: dict) -> None:
    """v2.0 多维估值卡片"""
    import html as _html
    esc = _html.escape  # 防御性转义所有从 ind 取的字符串值

    # --- 核心值 ---
    temp_primary = ind.get("composite_temperature")  # 三元加权（新）
    temp_old     = ind.get("temperature")             # 双因子（兼容）
    is_fallback  = ind.get("fallback_mode", False)

    # 展示用温度：优先三元加权；没有则降级双因子
    temp_display = temp_primary if temp_primary is not None else temp_old
    status = ind.get("status", "数据不足")
    color  = COLOR_MAP.get(status, "#6b7280")
    icon   = STATUS_ICON.get(status, "⚪")

    # --- 区域判定 ---
    zone_color, zone_label = _section_zone_color(
        temp_display, ind.get("crowding_percentile")
    )

    # --- 标签区 ---
    badges: list[str] = []
    if is_fallback:
        badges.append('<span style="background:#fef3c7; color:#92400e; padding:2px 8px; border-radius:10px; font-size:11px;">🔄 降级双因子</span>')
    if ind.get("is_proxy"):
        badges.append('<span style="background:#e0e7ff; color:#3730a3; padding:2px 8px; border-radius:10px; font-size:11px;">替代口径</span>')
    if ind.get("sample_insufficient"):
        badges.append('<span style="background:#fee2e2; color:#991b1b; padding:2px 8px; border-radius:10px; font-size:11px;">样本不足</span>')
    if ind.get("stale"):
        badges.append('<span style="background:#f3f4f6; color:#374151; padding:2px 8px; border-radius:10px; font-size:11px;">stale</span>')

    # --- 温度数字 ---
    if temp_display is not None:
        temp_big = f'<span style="font-size:44px; font-weight:800; color:{color};">{temp_display:.1f}</span>'
        if is_fallback:
            temp_sub = '<span style="font-size:11px; color:#92400e;">（样本不足，回退双因子）</span>'
        else:
            temp_sub = f'<span style="font-size:11px; color:#6b7280;">三元加权 PE×40%+PB×40%+ERP×20%</span>'
    else:
        temp_big = '<span style="font-size:28px; font-weight:600; color:#9ca3af;">--</span>'
        temp_sub = ''

    thermometer = _thermometer_bar(temp_display, color) if temp_display is not None else ""

    # --- 预警标签（warnings 文本也要 esc 防御）---
    warn_html = ""
    warnings = ind.get("warnings", [])
    if warnings:
        warn_items = "".join(
            f'<div style="background:#fef2f2; color:#b91c1c; padding:3px 10px; border-radius:8px; font-size:11px; margin:2px 0;">⚠️ {esc(w)}</div>'
            for w in warnings
        )
        warn_html = f'<div style="margin-top:8px;">{warn_items}</div>'

    # --- PE/PB 标准差 ---
    pe_z_pill = _zscore_pill("PE", ind.get("pe_std_dev"))
    pb_z_pill = _zscore_pill("PB", ind.get("pb_std_dev"))

    # --- ERP 区 ---
    erp_html = ""
    erp_pct = ind.get("erp_percentile")
    erp_val = ind.get("current_erp")
    if erp_pct is not None:
        erp_html = f"""
        <div style="background:#f0f9ff; border-radius:8px; padding:8px 12px; margin-top:8px;">
          <div style="font-size:11px; color:#0369a1; font-weight:600;">💹 股债性价比 (ERP)</div>
          <div style="font-size:18px; font-weight:700; color:#0c4a6e;">
            {erp_val * 100:.2f}% <span style="font-size:11px; font-weight:400; color:#64748b;">(1/PE-TTM - r₁₀y)</span>
          </div>
          {_mini_bar("ERP 历史分位", erp_pct, "#0ea5e9", negative=True)}
          <div style="font-size:10px; color:#64748b;">
            当前 10Y 国债收益率: <b>{esc(str(ind.get('current_yield_10y', '--')))}%</b>
          </div>
        </div>"""
    else:
        erp_html = f"""
        <div style="background:#f3f4f6; border-radius:8px; padding:8px 12px; margin-top:8px; color:#9ca3af; font-size:12px;">
          💹 ERP 分位: N/A（三元加权自动降级）
        </div>"""

    # --- 股息率 ---
    div_html = ""
    if ind.get("dividend_yield") is not None:
        d = ind["dividend_yield"]
        d_pct = ind.get("dividend_pct")
        div_html = f"""
        <div style="display:flex; align-items:center; gap:10px; font-size:12px;">
          <span style="color:#6b7280;">💰 股息率</span>
          <span style="font-weight:600; color:#374151;">{d:.2f}%</span>
          {_mini_bar("历史分位", d_pct, "#8b5cf6") if d_pct is not None else '<span style="color:#9ca3af; font-size:11px;">分位暂缺</span>'}
        </div>"""
    else:
        div_html = '<div style="font-size:12px; color:#9ca3af;">💰 股息率: N/A（数据源暂缺）</div>'

    # --- 拥挤度 ---
    crowd_html = ""
    crowd_pct = ind.get("crowding_percentile")
    if crowd_pct is not None:
        crowd_html = _mini_bar("🎯 拥挤度 (ETF换手率)", crowd_pct,
                               "#f97316",
                               note="", negative=False)
    else:
        crowd_html = '<div style="font-size:12px; color:#9ca3af;">🎯 拥挤度: N/A（数据源暂缺）</div>'

    # --- 拼接卡片 ---
    card_html = f"""
    <div style="
      background:white; border-radius:14px; padding:18px 22px;
      box-shadow:0 2px 12px rgba(0,0,0,.08);
      border-top:6px solid {zone_color}; height:100%;">

      <!-- 顶部：名称 + 状态 + 区域 -->
      <div style="display:flex; justify-content:space-between; align-items:flex-start;">
        <div>
          <div style="font-size:16px; font-weight:600; color:#111827;">{esc(str(ind['name']))}</div>
          <div style="font-size:12px; color:#6b7280; margin-top:2px;">
            {esc(str(ind.get('code','')))} · 数据日 {esc(str(ind.get('latest_date','--')))} · 样本 {ind.get('sample_years',0):.1f}年
          </div>
        </div>
        <div style="text-align:right;">
          {temp_big}
          <div style="font-size:12px; color:{color}; font-weight:600; margin-top:-4px;">
            {icon} {status}
          </div>
        </div>
      </div>
      <div style="font-size:10px; color:#9ca3af; margin-top:2px;">{temp_sub}</div>

      <!-- 温度计 -->
      <div style="margin:12px 0 6px;">{thermometer}</div>

      <!-- 区域标签 -->
      <div style="background:{zone_color}22; border-left:3px solid {zone_color};
                  padding:4px 10px; border-radius:4px; font-size:11px; font-weight:600;
                  color:{zone_color}; margin:4px 0;">
        {zone_label}
      </div>

      <!-- PE/PB/标准差 -->
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:8px;">
        {_mini_bar("PE 分位", ind.get("pe_percentile"), "#3b82f6")}
        {_mini_bar("PB 分位", ind.get("pb_percentile"), "#8b5cf6")}
      </div>
      <div style="display:flex; gap:6px; margin-top:6px;">
        {pe_z_pill}
        {pb_z_pill}
      </div>

      <!-- ERP 板块 -->
      {erp_html}

      <!-- 股息率 + 拥挤度（并排） -->
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:10px;">
        <div>{div_html}</div>
        <div>{crowd_html}</div>
      </div>

      <!-- 预警标签 -->
      {warn_html}

      <!-- 标签 -->
      <div style="margin-top:8px; display:flex; gap:4px; flex-wrap:wrap;">
        {"".join(badges)}
      </div>

      <!-- 🎯 策略与仓位板块 -->
      {_render_strategy_block(ind) if ind.get("strategy") else _render_strategy_block_placeholder()}
    </div>"""

    # 用 components.v1.html 而非 st.markdown，避免 Streamlit markdown 引擎
    # 对长 HTML（6000+ 字符，50 个 div 嵌套）做白名单过滤导致整体降级为 code block
    st.components.v1.html(card_html, height=900, scrolling=True)


# ------------------------------------------------------------
# 主界面块
# ------------------------------------------------------------

def render_header(payload: dict) -> None:
    col_title, col_status = st.columns([3, 1])
    with col_title:
        st.title("🌡️ A股指数温度表 v2.0")
        st.caption(
            f"**三元加权温度** = PE历史分位 × 40% + PB历史分位 × 40% + **股债性价比(ERP)历史分位** × 20%"
            f" ·  数据源：{payload.get('source','--')}  "
            f"·  历史窗口：近 {payload.get('window_years','--')} 年"
        )
        st.caption(
            "🧭 **专业框架**：拒绝单一数字结论，温度 × 标准差偏离 × 股债性价比 × 拥挤度 交叉验证"
        )
    with col_status:
        st.metric("更新时间", payload.get("update_date", "--"))
        st.caption(payload.get("update_time", ""))


def render_summary_v2(indices: list[dict]) -> None:
    """v2.0 概览：区域计数 + 三元/降级 + 拥挤度统计"""
    low  = [i for i in indices if i.get("status") == "低估"]
    mid  = [i for i in indices if i.get("status") == "中性"]
    high = [i for i in indices if i.get("status") == "高估"]
    fallback = [i for i in indices if i.get("fallback_mode")]
    crowd_ok = [i for i in indices if i.get("crowding_status") == "OK"]
    safe_zone = [i for i in indices
                 if i.get("composite_temperature") is not None
                 and i.get("composite_temperature") <= 25
                 and i.get("crowding_percentile") is not None
                 and i["crowding_percentile"] <= 20]
    risk_zone = [i for i in indices
                 if i.get("composite_temperature") is not None
                 and i.get("composite_temperature") >= 50
                 and i.get("crowding_percentile") is not None
                 and i["crowding_percentile"] >= 90]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🟢 低估", len(low), help="温度 ≤ 25°")
    c2.metric("🟡 中性", len(mid), help="25° < 温度 < 75°")
    c3.metric("🔴 高估", len(high), help="温度 ≥ 75°")
    c4.metric("📊 总数", len(indices), help=f"三元加权: {len(indices)-len(fallback)} | 降级双因子: {len(fallback)}")

    # 区域计数
    if crowd_ok:
        z1, z2, z3 = st.columns(3)
        z1.metric("🟢 安全区", len(safe_zone), help="估值低 + 拥挤低 → 配置舒适区")
        z2.metric("🔴 风险区", len(risk_zone), help="估值不低 + 拥挤极高 → 警惕过热")
        z3.metric("🎯 拥挤度已覆盖", f"{len(crowd_ok)}/{len(indices)}", help="ETF 换手率代理")

    # 阈值说明
    st.markdown(f"""
    <div style="background:#f9fafb; border-left:4px solid #3b82f6; padding:12px 16px;
                border-radius:4px; font-size:13px; color:#374151; margin:10px 0 20px;">
      <b>🧭 估值判定框架 v2.0：</b><br>
      ① <b>三元加权温度</b>（PE×40 + PB×40 + ERP×20）是核心锚点<br>
      ② <b>标准差偏离</b> 识别「温度中性但绝对估值极端」的背离<br>
      ③ <b>ERP 历史分位</b> 衡量股债性价比（分位越低股票相对债券越有吸引力）<br>
      ④ <b>拥挤度</b>（ETF 换手率代理）判断「便宜但无人要」还是「贵且大家抢」
    </div>""", unsafe_allow_html=True)


def render_freshness_banner(payload: dict, indices: list[dict]) -> None:
    """v2 适配的 freshness banner"""
    stale_list = [i for i in indices if i.get("stale")]
    err_list = [i for i in indices if i.get("error")]
    crowd_na = [i for i in indices if i.get("crowding_percentile") is None]
    div_na = [i for i in indices if i.get("dividend_yield") is None]

    if stale_list or err_list:
        lines = []
        for i in stale_list:
            lines.append(f"- 🔶 {i['name']}：数据陈旧（乐咕乐股回退缓存）")
        for i in err_list:
            lines.append(f"- ❌ {i['name']}：{i['error'][:40]}")
        st.warning(f"⚠️ **以下指数异常，已降级展示旧值：**\n\n" + "\n".join(lines))

    na_notes = []
    if crowd_na:
        na_notes.append(f"拥挤度接口暂缺 ({len(crowd_na)} 只 ETF 换手率未获取)")
    if div_na:
        na_notes.append(f"股息率历史分位暂缺 (乐咕乐股 stock_a_gxl_lg 接口不可用)")
    if na_notes:
        st.info("💡 **以下辅助维度暂缺，不影响主估值引擎：**\n\n- " + "\n- ".join(na_notes))


def render_cards_section(indices: list[dict]) -> None:
    st.subheader("🌡️ 多维估值卡片")

    col_sort1, col_sort2 = st.columns([1, 5])
    with col_sort1:
        sort_dir = st.radio("排序", ["温度升序（最低估在前）", "温度降序"],
                            index=0, label_visibility="collapsed")
    sorted_indices = sorted(
        indices,
        key=lambda i: (i.get("composite_temperature") if i.get("composite_temperature") is not None
                       else (i.get("temperature") if i.get("temperature") is not None else 999)),
        reverse=(sort_dir == "温度降序"),
    )

    n_cols = 2  # v2 卡片更宽，2 列更舒适
    rows = [sorted_indices[i:i + n_cols] for i in range(0, len(sorted_indices), n_cols)]
    for row in rows:
        cols = st.columns(n_cols)
        for col, ind in zip(cols, row):
            with col:
                render_index_card(ind)


def render_detail_table_v2(indices: list[dict]) -> None:
    """v2 全部指标明细"""
    with st.expander("📋 全部指标明细（点击展开）", expanded=False):
        rows = []
        for i in indices:
            rows.append({
                "名称":             i["name"],
                "状态":             i.get("status", "--"),
                "三元加权温度":     f"{i.get('composite_temperature','--')}",
                "双因子温度":       f"{i.get('temperature','--')}",
                "降级":             "是" if i.get("fallback_mode") else "",
                "PE分位":           f"{i.get('pe_percentile','--')}",
                "PB分位":           f"{i.get('pb_percentile','--')}",
                "ERP分位":          f"{i.get('erp_percentile','--')}",
                "ERP当前值":        f"{i.get('current_erp','--')}",
                "PE标准差":         f"{i.get('pe_std_dev','--')}",
                "PB标准差":         f"{i.get('pb_std_dev','--')}",
                "股息率":           f"{i.get('dividend_yield','--')}",
                "股息率分位":       f"{i.get('dividend_pct','--')}",
                "拥挤度分位":       f"{i.get('crowding_percentile','--')}",
                "10Y国债":          f"{i.get('current_yield_10y','--')}%",
                "样本年限":         f"{i.get('sample_years',0):.1f}",
                "预警":             "、".join(i.get("warnings", []))[:50],
            })
        df = pd.DataFrame(rows)

        def _color_status(val: str):
            return f"background-color:{COLOR_MAP.get(val,'#ffffff')}; color:white"

        st.dataframe(
            df.style.map(_color_status, subset=["状态"]),
            use_container_width=True, hide_index=True,
        )


def render_sidebar_v2():
    with st.sidebar:
        st.header("⚙️ 控制面板")

        if st.button("🔄 重新拉取并刷新", type="primary", use_container_width=True):
            with st.spinner("正在拉取 PE/PB + 国债收益率 + 辅助维度..."):
                payload = trigger_refresh()
            st.success("✅ 已刷新！")
            time.sleep(0.8)
            st.rerun()

        st.divider()
        st.caption("💡 数据缓存：60秒")
        st.caption("📂 缓存文件：cache_latest.json")
        st.caption("🤖 GitHub Actions 每日 15:30 (UTC+8) 自动更新")

        st.divider()
        with st.expander("🧮 计算方法 v2.0", expanded=False):
            st.markdown("""
            ```
            三元加权温度 = PE分位 × 40%
                         + PB分位 × 40%
                         + ERP分位 × 20%

            ERP = 1/PE_TTM - r_10y
            ```
            - **PE/PB 口径**：乐咕乐股滚动市盈率 / 市值加权市净率
            - **10Y 国债收益率**：bond_zh_us_yield_em（中证全历史）
            - **分位算法**：`pd.rank(pct=True)` 历史排名
            - **标准差偏离**：(当前值 - 历史均值) / 历史标准差
            - **拥挤度**：ETF 换手率历史分位（可用即接入，不可用则 N/A）
            - **股息率**：stock_a_gxl_lg（可用即接入，不可用则 N/A）
            - **降级条件**：样本 < 10 年 或 ERP 缺失 → 回退双因子 PE×50+PB×50
            """)

        st.divider()
        st.markdown("""
        **🧭 估值判定交叉验证**

        | 维度 | 信号 |
        |------|------|
        | 温度 | 锚定当前估值区间 |
        | ERP 分位 | 股票 vs 债券吸引力 |
        | PE z-score | 背离预警（温度中性但绝对水位极端） |
        | 拥挤度 | 便宜无人要 vs 贵且大家抢 |
        | 股息率 | 底仓安全垫 |
        """)


# ------------------------------------------------------------
# 板块温度地图 Tab 渲染
# ------------------------------------------------------------

def _sector_temp_color(temp: float) -> str:
    """板块温度颜色阈值（与宽基一致：≤20 绿，≤40 深绿，40-60 黄，≥80 红）"""
    if temp <= 20: return "#16a34a"    # 深绿：黄金坑
    if temp <= 30: return "#22c55e"    # 绿：定投区
    if temp <= 40: return "#84cc16"    # 浅绿：低估值
    if temp <= 60: return "#f59e0b"    # 黄：中性
    if temp <= 75: return "#f97316"    # 橙：偏高
    return "#dc2626"                   # 红：超热


def _render_sector_tile(ind: dict) -> str:
    """单个板块温度瓦片（HTML，热力风格）"""
    import html as _html
    esc = _html.escape
    temp = ind.get("temperature", 50)
    color = _sector_temp_color(temp)
    # 状态徽章
    status = ind.get("status", "⏳中性")
    # 因子权重小字
    factors = ind.get("factors", [])
    factor_text = " + ".join(
        f"{int(f['weight']*100)}%·{f['name'].upper()}" for f in factors
    ) if factors else ""
    # 数据源标签
    src = ind.get("source", "估值因子")
    src_badge = (
        '<span style="background:#dbeafe; color:#1e40af; padding:1px 6px; border-radius:8px; '
        'font-size:9px;">估值因子</span>'
        if src == "估值因子" else
        '<span style="background:#fef3c7; color:#92400e; padding:1px 6px; border-radius:8px; '
        'font-size:9px;">价格兜底</span>'
    )
    # 历史短标签
    short_badge = (
        '<span style="background:#fee2e2; color:#991b1b; padding:1px 6px; border-radius:8px; '
        'font-size:9px;">历史短</span>'
        if ind.get("is_short_history") else ""
    )
    # 温度计条
    pct = max(0, min(100, temp))
    thermometer = f"""
    <div style="height:5px; background:#e5e7eb; border-radius:3px; margin:6px 0 4px;">
      <div style="width:{pct}%; height:100%; background:{color}; border-radius:3px; transition:width .4s;"></div>
    </div>"""

    card_html = f"""
    <div style="
      background:white; border-radius:10px; padding:12px 14px;
      box-shadow:0 1px 4px rgba(0,0,0,.06);
      border-left:4px solid {color};
      height:100%;">
      <!-- 顶部代码 + 类别 -->
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <div style="font-size:11px; color:#6b7280; font-weight:500;">
          {esc(str(ind['code']))} · {esc(str(ind.get('category_cn','')))}
        </div>
        <div style="display:flex; gap:3px;">{src_badge}{short_badge}</div>
      </div>
      <!-- 温度大字 + 状态 -->
      <div style="display:flex; justify-content:space-between; align-items:flex-end; margin-top:4px;">
        <span style="font-size:32px; font-weight:800; color:{color}; line-height:1;">
          {temp:.1f}<span style="font-size:16px;">°</span>
        </span>
        <span style="font-size:13px; font-weight:600; color:{color};">{status}</span>
      </div>
      {thermometer}
      <!-- 因子权重 + 月份 -->
      <div style="font-size:10px; color:#9ca3af; margin-top:2px; line-height:1.3;">
        {factor_text}
      </div>
      <div style="font-size:10px; color:#d1d5db; margin-top:1px;">
        {ind.get('months','--')}月数据{(' · ' + ind['date']) if ind.get('date') else ''}
      </div>
    </div>"""
    return card_html


def render_sector_overview(payload: dict, indices: list[dict]) -> None:
    """板块概览指标卡"""
    hot = [i for i in indices if i["temperature"] >= 75]
    warn_high = [i for i in indices if 60 <= i["temperature"] < 75]
    neutral = [i for i in indices if 30 < i["temperature"] < 60]
    warn_low = [i for i in indices if 20 < i["temperature"] <= 30]
    golden = [i for i in indices if i["temperature"] <= 20]
    price_fallback = [i for i in indices if i.get("source") == "价格兜底"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🎯 黄金坑", len(golden), help="≤ 20° — 左侧大额定投区")
    c2.metric("🟢 定投区", len(warn_low), help="20° ~ 30° — 左侧分批建仓")
    c3.metric("🟡 中性", len(neutral), help="30° ~ 60° — 持有观望")
    c4.metric("🟠 偏高", len(warn_high), help="60° ~ 75° — 右侧减仓")
    c5.metric("🔴 超热", len(hot), help="≥ 75° — 止盈清仓区")

    # 数据源分布
    st.caption(f"📌 数据源：估值因子 {len(indices)-len(price_fallback)}/{len(indices)} · 价格兜底 {len(price_fallback)}")
    st.caption(f"🕐 更新于 {payload.get('generated_at','--')}")


def render_sector_tiles_by_category(indices: list[dict],
                                     categories_filter: list[str] | None = None,
                                     sort_order: str = "温度升序") -> None:
    """按类别分组渲染板块温度瓦片网格"""
    from collections import defaultdict
    import html as _html

    # 过滤 + 排序
    if categories_filter:
        indices = [i for i in indices if i["category_cn"] in categories_filter]

    reverse = (sort_order == "温度降序")
    indices = sorted(indices, key=lambda i: i["temperature"], reverse=reverse)

    # 按类别分组（保持预定义顺序）
    cat_order = ["宽基", "金融周期", "消费医药", "科技成长", "强周期"]
    grouped: dict[str, list] = defaultdict(list)
    for i in indices:
        grouped[i["category_cn"]].append(i)

    cat_emoji = {"宽基": "🏛️", "金融周期": "🏦", "消费医药": "🛒",
                 "科技成长": "🚀", "强周期": "⚙️"}

    for cat_name in cat_order:
        if cat_name not in grouped or not grouped[cat_name]:
            continue
        items = grouped[cat_name]

        st.markdown(
            f"**{cat_emoji.get(cat_name,'📌')} {cat_name}** "
            f"<span style='color:#9ca3af; font-size:12px;'>（{len(items)} 个指数）</span>",
            unsafe_allow_html=True)

        n_cols = 4
        for row_start in range(0, len(items), n_cols):
            row_items = items[row_start : row_start + n_cols]
            cols = st.columns(n_cols)
            for col, ind in zip(cols, row_items):
                with col:
                    st.components.v1.html(
                        _render_sector_tile(ind), height=130, scrolling=False)


def render_sector_detail_table(indices: list[dict]) -> None:
    """板块明细表"""
    with st.expander("📋 全部板块温度明细表", expanded=False):
        rows = []
        for i in indices:
            rows.append({
                "代码": i["code"],
                "类别": i["category_cn"],
                "温度": f"{i['temperature']:.1f}°",
                "状态": i["status"],
                "数据月份": i["months"],
                "数据源": i["source"],
                "历史短": "⚠️" if i.get("is_short_history") else "",
                "因子权重": " + ".join(
                    f"{int(f['weight']*100)}%·{f['name']}" for f in i.get("factors", [])) or "--",
                "日期": i.get("date", "--"),
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True, height=400)


def render_sector_tab() -> None:
    """Tab2 完整渲染"""
    st.markdown("""
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <div>
        <h3 style="margin:0;">📊 板块温度地图</h3>
        <span style="color:#6b7280; font-size:13px;">
          5 大类自适应权重 · 46 个板块指数 · 温度越低越便宜
        </span>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # 加载数据
    payload = load_sector_cache(str(CACHE_SECTOR_PATH))
    if payload is None:
        st.error("""
        ❌ 找不到 `cache_sector.json`。

        请先运行：
        ```powershell
        python runner_sector.py
        ```
        """)
        return

    indices = payload.get("indices", [])
    if not indices:
        st.warning("板块缓存存在但为空。")
        return

    # === 过滤器 ===
    col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
    with col_f1:
        all_cats = sorted({i["category_cn"] for i in indices})
        categories_filter = st.multiselect(
            "过滤类别", all_cats, default=all_cats,
            help="空选 = 全部类别")
        if not categories_filter:
            categories_filter = None
    with col_f2:
        all_statuses = sorted({i["status"] for i in indices})
        status_filter = st.multiselect(
            "过滤状态", all_statuses, default=all_statuses,
            help="定投 / 中性 / 超热")
        if not status_filter:
            status_filter = None
    with col_f3:
        sort_order = st.radio("排序", ["温度升序", "温度降序"],
                              index=0, label_visibility="collapsed")

    # === 概览 ===
    render_sector_overview(payload, indices)

    # === 分组瓦片 ===
    render_sector_tiles_by_category(
        [i for i in indices if status_filter is None or i["status"] in status_filter],
        categories_filter, sort_order)

    # === 明细表 ===
    render_sector_detail_table(indices)


def render_sector_sidebar():
    with st.sidebar:
        st.divider()
        st.header("🗺️ 板块地图")
        if st.button("🔄 板块数据刷新", key="btn_sector_refresh",
                     use_container_width=True):
            with st.spinner("正在拉取全板块温度..."):
                trigger_sector_refresh()
            st.success("✅ 已刷新！")
            time.sleep(0.6)
            st.rerun()
        st.caption("📂 缓存文件：cache_sector.json")
        st.caption("🤖 GitHub Actions 每日 16:00 自动更新")

        with st.expander("📐 板块类型配置"):
            st.markdown("""
            | 类别 | 因子权重 |
            |------|---------|
            | 🏛️ 宽基 | PE 40% + PB 40% + ERP 20% |
            | 🏦 金融周期 | PB 60% + PE 20% + 股息率 20% |
            | 🛒 消费医药 | PE 50% + PB 30% + ROE 20% |
            | 🚀 科技成长 | PS 50% + 拥挤度 50% |
            | ⚙️ 强周期 | PB 45% + PE 35% + 股息率 20% |
            """)


# ------------------------------------------------------------
# 入口
# ------------------------------------------------------------

def main():
    render_sidebar_v2()
    render_sector_sidebar()

    # --- Tab 切换 ---
    tab1, tab2 = st.tabs([
        "🌡️ 指数温度表（宽基）",
        "🗺️ 板块温度地图（全板块）",
    ])

    with tab1:
        payload = load_cache(str(CACHE_PATH))
        if payload is None:
            st.error("""
            ❌ 找不到 `cache_latest.json`。请先运行 `python runner_plus.py`
            """)
            st.stop()
        indices = payload.get("indices", [])
        if not indices:
            st.warning("缓存文件存在但 indices 为空。")
            st.stop()
        has_composite = any(i.get("composite_temperature") is not None for i in indices)
        render_freshness_banner(payload, indices)
        render_header(payload)
        if has_composite:
            render_summary_v2(indices)
        else:
            low = [i for i in indices if i.get("status") == "低估"]
            mid = [i for i in indices if i.get("status") == "中性"]
            high = [i for i in indices if i.get("status") == "高估"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("🟢 低估", len(low))
            c2.metric("🟡 中性", len(mid))
            c3.metric("🔴 高估", len(high))
            c4.metric("📊 总数", len(indices))
        render_cards_section(indices)
        render_detail_table_v2(indices)

    with tab2:
        render_sector_tab()


if __name__ == "__main__":
    main()
