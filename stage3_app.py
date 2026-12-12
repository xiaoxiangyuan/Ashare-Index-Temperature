"""
阶段3：Streamlit 前端
====================
运行: streamlit run stage3_app.py
数据源: 直接读 cache_latest.json（阶段2产物）
       如果缓存不存在，会提示先跑 stage2_main.py

颜色语义（全局冻结）:
  🟢 低估  temperature <= 25   #22c55e
  🟡 中性  25 < temp < 75     #f59e0b
  🔴 高估  temperature >= 75   #ef4444
  ⚪ 数据不足 / stale          #6b7280
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import streamlit as st
import pandas as pd

from cache_writer import read_cache, write_cache
from config import TEMPERATURE_HIGH, TEMPERATURE_LOW

# ---- 配置 ----
st.set_page_config(
    page_title="A股指数温度表",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CACHE_PATH = Path(__file__).parent / "cache_latest.json"

# 冻结的颜色 -> 含义映射表（经验教训：避免颜色语义漂移）
COLOR_MAP = {
    "低估": "#22c55e",
    "中性": "#f59e0b",
    "高估": "#ef4444",
    "数据不足": "#6b7280",
    "拉取失败": "#6b7280",
}

STATUS_ICON = {
    "低估": "🟢",
    "中性": "🟡",
    "高估": "🔴",
    "数据不足": "⚪",
    "拉取失败": "❌",
}


# ------------------------------------------------------------
# 数据层
# ------------------------------------------------------------

@st.cache_data(ttl=60)  # 60秒内不重复读磁盘
def load_data(path: str) -> dict | None:
    """读缓存 JSON，阶段2产物。"""
    return read_cache(Path(path))


def trigger_refresh():
    """从源数据重新拉一次（点按钮触发）"""
    from fetcher import fetch_all
    from calculator import calculate_all

    raws = fetch_all()
    results = calculate_all(raws)
    write_cache(results, CACHE_PATH)
    st.cache_data.clear()
    return read_cache(CACHE_PATH)


# ------------------------------------------------------------
# 组件：温度计卡片
# ------------------------------------------------------------

def _thermometer_css(temp: float, color: str) -> str:
    """
    纯 CSS 温度计（0-100 度）：
    [  [|||||  ]    ]  数字
    0               100
    """
    pct = max(0, min(100, temp))
    return f"""
    <div style="position:relative; height:22px; background:#e5e7eb; border-radius:11px; overflow:hidden;">
      <div style="width:{pct}%; height:100%; background:{color};
                  border-radius:11px; transition:width .6s ease-out;"></div>
      <div style="position:absolute; inset:0; display:flex; align-items:center;
                  justify-content:space-between; padding:0 10px;
                  font-size:11px; color:#374151; font-weight:500;">
        <span>0</span><span>{temp:.1f}°</span><span>100</span>
      </div>
    </div>
    """


def _percentile_bar(label: str, pct: float | None) -> str:
    """PE/PB 分位小条"""
    if pct is None:
        return f"<div style='color:#9ca3af; font-size:12px;'>{label}: 暂无数据</div>"
    return f"""
    <div style="font-size:12px; color:#4b5563; margin:2px 0;">
      {label}: <b>{pct:.1f}%</b>
      <div style="height:6px; background:#f3f4f6; border-radius:3px; margin-top:2px;">
        <div style="width:{pct}%; height:100%; background:#3b82f6; border-radius:3px;"></div>
      </div>
    </div>
    """


def render_index_card(ind: dict) -> None:
    """渲染单只指数的温度卡片"""
    status = ind.get("status", "数据不足")
    color  = COLOR_MAP.get(status, "#6b7280")
    icon   = STATUS_ICON.get(status, "⚪")
    temp   = ind.get("temperature")

    # 标签区
    badges: list[str] = []
    if ind.get("is_proxy"):
        badges.append('<span style="background:#fef3c7; color:#92400e; padding:2px 8px; border-radius:10px; font-size:11px;">替代口径</span>')
    if ind.get("sample_insufficient"):
        badges.append('<span style="background:#fee2e2; color:#991b1b; padding:2px 8px; border-radius:10px; font-size:11px;">样本不足</span>')
    if ind.get("stale"):
        badges.append('<span style="background:#f3f4f6; color:#374151; padding:2px 8px; border-radius:10px; font-size:11px;">stale</span>')
    if ind.get("error"):
        badges.append(f'<span style="background:#fee2e2; color:#991b1b; padding:2px 8px; border-radius:10px; font-size:11px;">{ind["error"][:20]}</span>')

    temp_html = (
        f'<span style="font-size:40px; font-weight:700; color:{color};">{temp:.1f}</span>'
        if temp is not None
        else '<span style="font-size:28px; font-weight:600; color:#9ca3af;">--</span>'
    )
    thermometer = _thermometer_css(temp, color) if temp is not None else ""

    card_html = f"""
    <div style="
      background:white; border-radius:14px; padding:18px 22px;
      box-shadow:0 2px 12px rgba(0,0,0,.08); border-top:6px solid {color};
      height:100%;">
      <div style="display:flex; justify-content:space-between; align-items:flex-start;">
        <div>
          <div style="font-size:16px; font-weight:600; color:#111827;">{ind['name']}</div>
          <div style="font-size:12px; color:#6b7280; margin-top:2px;">
            {ind.get('code','')} · 数据日 {ind.get('latest_date','--')} · 样本 {ind.get('sample_years',0):.1f}年
          </div>
        </div>
        <div style="text-align:right;">
          {temp_html}
          <div style="font-size:12px; color:{color}; font-weight:600; margin-top:-4px;">
            {icon} {status}
          </div>
        </div>
      </div>
      <div style="margin:12px 0 6px;">{thermometer}</div>
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:10px;">
        {_percentile_bar("PE 分位", ind.get("pe_percentile"))}
        {_percentile_bar("PB 分位", ind.get("pb_percentile"))}
      </div>
      <div style="font-size:11px; color:#9ca3af; margin-top:10px;">
        PE={ind.get('pe_latest','--')}, PB={ind.get('pb_latest','--')}
      </div>
      <div style="margin-top:8px; display:flex; gap:4px; flex-wrap:wrap;">
        {"".join(badges)}
      </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


# ------------------------------------------------------------
# 主界面
# ------------------------------------------------------------

def render_freshness_banner(payload: dict, indices: list[dict]) -> None:
    """
    顶部数据新鲜度/容错警告条。
    - global_stale（runner.py 所有指数失败）→ 红色严重警告
    - 部分指数 stale / error → 黄色降级警告
    - 数据日陈旧（>30天，月频）→ 蓝色温和提醒
    """
    from datetime import datetime, timezone, timedelta

    banner_shown = False

    # 1) 整体失败
    if payload.get("global_stale"):
        err = payload.get("global_error", "数据拉取失败")
        st.error(
            f"🔴 **整体数据失败！** {err}\n\n"
            f"当前展示的缓存可能是旧数据，请勿据此决策。"
            f"请点击侧边栏「重新拉取并刷新」或等下次定时任务。"
        )
        banner_shown = True

    # 2) 部分指数 stale / error
    stale_list = [i for i in indices if i.get("stale")]
    err_list   = [i for i in indices if i.get("error")]
    if stale_list or err_list:
        lines = []
        for i in stale_list:
            lines.append(f"- 🔶 {i['name']}：数据陈旧（{i.get('error','旧值沿用')}）")
        for i in err_list:
            lines.append(f"- ❌ {i['name']}：{i['error']}")
        st.warning(
            f"⚠️ **以下指数异常，已降级展示旧值：**\n\n" + "\n".join(lines) +
            "\n\n其他指数数据正常。"
        )
        banner_shown = True

    # 3) 数据新鲜度（用最新数据日 vs 今天，月频则 30 天为阈值）
    latest_date = max(
        (datetime.strptime(i["latest_date"], "%Y-%m-%d")
         for i in indices if i.get("latest_date")),
        default=None,
    )
    if latest_date is not None:
        days = (datetime.now() - latest_date).days
        if days > 30:
            st.info(f"📌 最新数据日距今 **{days} 天**（月频更新，正常）")
        elif days > 7:
            st.info(f"📌 最新数据日距今 **{days} 天**")
        # 否则不显示（当天或昨天更新）

    if banner_shown:
        st.divider()


def render_header(payload: dict) -> None:
    """顶部标题 + 状态栏"""
    col_title, col_status = st.columns([3, 1])
    with col_title:
        st.title("🌡️ A股指数温度表")
        st.caption(
            f"温度 = PE历史分位 × 50% + PB历史分位 × 50%  "
            f"·  数据源：{payload.get('source','--')}  "
            f"·  历史窗口：近 {payload.get('window_years','--')} 年"
        )
    with col_status:
        st.metric("更新时间", payload.get("update_date", "--"))
        st.caption(payload.get("update_time", ""))


def render_summary(indices: list[dict]) -> None:
    """概览统计：低估/中性/高估 计数 + 温度阈值说明"""
    low  = [i for i in indices if i.get("status") == "低估"]
    mid  = [i for i in indices if i.get("status") == "中性"]
    high = [i for i in indices if i.get("status") == "高估"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🟢 低估", len(low), help=f"温度 ≤ {TEMPERATURE_LOW}°")
    c2.metric("🟡 中性", len(mid), help=f"{TEMPERATURE_LOW}° < 温度 < {TEMPERATURE_HIGH}°")
    c3.metric("🔴 高估", len(high), help=f"温度 ≥ {TEMPERATURE_HIGH}°")
    c4.metric("📊 总指数", len(indices))

    # 阈值说明条
    st.markdown(f"""
    <div style="background:#f9fafb; border-left:4px solid #3b82f6; padding:10px 16px;
                border-radius:4px; font-size:13px; color:#374151; margin:8px 0 18px;">
      <b>阈值说明：</b>
      温度 ≤ {TEMPERATURE_LOW}° → 🟢 低估（PE/PB 处于历史低位，适合买入）　|　
      {TEMPERATURE_LOW}° < 温度 < {TEMPERATURE_HIGH}° → 🟡 中性（合理区间）　|　
      温度 ≥ {TEMPERATURE_HIGH}° → 🔴 高估（PE/PB 处于历史高位，注意风险）
    </div>
    """, unsafe_allow_html=True)


def render_cards_section(indices: list[dict]) -> None:
    """温度计卡片区，每行 2-3 个自适应"""
    st.subheader("🌡️ 温度卡片")

    # 按温度升序（最低估在前），阶段2已排序；允许用户反转
    col_sort1, col_sort2 = st.columns([1, 5])
    with col_sort1:
        sort_dir = st.radio(
            "排序",
            ["温度升序（最低估在前）", "温度降序"],
            index=0,
            label_visibility="collapsed",
        )
    sorted_indices = sorted(
        indices,
        key=lambda i: (i.get("temperature") if i.get("temperature") is not None else 999),
        reverse=(sort_dir == "温度降序"),
    )

    # 网格布局：3 列自适应
    n_cols = 3
    rows = [sorted_indices[i:i + n_cols] for i in range(0, len(sorted_indices), n_cols)]
    for row in rows:
        cols = st.columns(n_cols)
        for col, ind in zip(cols, row):
            with col:
                render_index_card(ind)


def render_detail_table(indices: list[dict]) -> None:
    """底部明细表（可展开）"""
    with st.expander("📋 全部指标明细（点击展开）", expanded=False):
        rows = []
        for i in indices:
            rows.append({
                "名称":        i["name"],
                "代码":        i["code"],
                "温度":        f"{i.get('temperature','--')}",
                "PE分位":      f"{i.get('pe_percentile','--')}",
                "PB分位":      f"{i.get('pb_percentile','--')}",
                "状态":        i["status"],
                "PE当前值":    i.get("pe_latest", "--"),
                "PB当前值":    i.get("pb_latest", "--"),
                "样本年限":    f"{i.get('sample_years',0):.1f}",
                "数据日":      i.get("latest_date", "--"),
                "替代口径":    "是" if i.get("is_proxy") else "",
                "样本不足":    "是" if i.get("sample_insufficient") else "",
                "stale":       "是" if i.get("stale") else "",
            })
        df = pd.DataFrame(rows)

        def _color_status(val: str):
            return f"background-color:{COLOR_MAP.get(val,'#ffffff')}; color:white"

        st.dataframe(
            df.style.map(_color_status, subset=["状态"]),
            use_container_width=True,
            hide_index=True,
        )


def render_sidebar():
    """侧边栏：刷新 + 缓存信息"""
    with st.sidebar:
        st.header("⚙️ 控制面板")

        if st.button("🔄 重新拉取并刷新", type="primary", use_container_width=True):
            with st.spinner("正在从乐咕乐股接口拉取..."):
                payload = trigger_refresh()
            st.success("✅ 已刷新！")
            time.sleep(0.8)
            st.rerun()

        st.divider()
        st.caption("💡 数据缓存：60秒")
        st.caption("📂 缓存文件：cache_latest.json")
        st.caption("🤖 可配合 GitHub Actions 每日自动更新")

        st.divider()
        st.markdown("""
        **计算方法：**
        ```
        温度 = PE历史分位 × 50%
             + PB历史分位 × 50%
        ```
        - PE 口径：滚动市盈率（TTM）
        - PB 口径：市值加权市净率
        - 分位算法：`pd.rank(pct=True)` 历史排名
        """)


# ------------------------------------------------------------
# Entry
# ------------------------------------------------------------

def main():
    render_sidebar()

    payload = load_data(str(CACHE_PATH))
    if payload is None:
        st.error("""
        ❌ 找不到缓存文件 `cache_latest.json`。

        请先运行阶段2：
        ```powershell
        python stage2_main.py
        ```
        """)
        st.stop()

    indices = payload.get("indices", [])
    if not indices:
        st.warning("缓存文件存在但 indices 为空，"
                   "可能是所有指数拉取失败，请检查数据源。")
        # 即使空也渲染 freshness banner（可能有 global_stale）
        render_freshness_banner(payload, indices)
        st.stop()

    render_freshness_banner(payload, indices)
    render_header(payload)
    render_summary(indices)
    render_cards_section(indices)
    render_detail_table(indices)


if __name__ == "__main__":
    main()
