"""
回测可视化（Streamlit 原生图表版，零额外依赖）
=============================================
streamlit run backtest_app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="回测结果可视化", page_icon="📊", layout="wide")

OUT = Path(__file__).parent / "backtest_output"


@st.cache_data(ttl=60)
def load():
    eqs = sorted(OUT.glob("equity_*.parquet"))
    trs = sorted(OUT.glob("trades_*.parquet"))
    fcs = sorted(OUT.glob("factor_*.parquet"))
    if not eqs:
        st.error("❌ 先跑 python backtest.py"); st.stop()
    eq = pd.read_parquet(eqs[-1])
    tr = pd.read_parquet(trs[-1]) if trs else pd.DataFrame()
    fc = pd.read_parquet(fcs[-1]) if fcs else pd.DataFrame()
    for df in (eq, tr, fc):
        if not df.empty and "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
    return eq, tr, fc


def metrics(eq, fc):
    v = eq["value"].values; d = eq["date"]
    init, final = v[0], v[-1]
    ny = (d.iloc[-1] - d.iloc[0]).days / 365.25
    tot = final / init - 1
    cagr = final ** (1 / ny) / init ** (1 / ny) - 1 if ny > 0 else np.nan
    peak = np.maximum.accumulate(v)
    dd = (v - peak) / peak * 100
    mdd = dd.min()
    mi, pi = int(np.argmin(dd)), (int(np.argmax(v[: int(np.argmin(dd)) + 1])) if int(np.argmin(dd)) > 0 else 0)
    rets = pd.Series(v).pct_change().dropna()
    sh = (rets.mean() / rets.std()) * np.sqrt(12) if rets.std() > 0 else np.nan
    bench = (fc["price"].iloc[-1] / fc["price"].iloc[0] - 1) if not fc.empty else 0.0
    return dict(tot=tot, cagr=cagr, sh=sh, mdd=mdd,
                ds=d.iloc[pi], de=d.iloc[mi],
                bench=bench, init=init, final=final, ny=ny)


def main():
    st.title("📊 A股指数温度策略 · 历史回测可视化")
    st.caption("数据源: 乐咕乐股 PE/PB 月频 + 10Y 国债收益率 · 回测窗口 60 月 · 月频调仓")

    eq, tr, fc = load()
    m = metrics(eq, fc)

    # --- 指标卡 ---
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("策略总收益", f"{m['tot']*100:+.1f}%")
    c2.metric("CAGR", f"{m['cagr']*100:+.2f}%")
    c3.metric("最大回撤", f"{m['mdd']:.1f}%", f"{m['ds'].date()}→{m['de'].date()}")
    c4.metric("夏普比率", f"{m['sh']:.2f}")
    c5.metric("Buy&Hold", f"{m['bench']*100:+.1f}%")
    st.caption(f"初始 ¥{m['init']:,.0f} → 终值 ¥{m['final']:,.0f} · 回测 {m['ny']:.1f} 年")

    # --- 图1: 资金曲线 ---
    st.subheader("① 资金曲线 vs Buy&Hold")
    strat = eq.assign(策略=eq["value"] / eq["value"].iloc[0]).set_index("date")["策略"]
    if not fc.empty:
        bench = (fc.assign(BuyHold=fc["price"] / fc["price"].iloc[0])
                   .set_index("date")["BuyHold"])
        merged = pd.concat([strat, bench], axis=1).ffill()
    else:
        merged = strat.to_frame("策略")
    st.line_chart(merged, height=380, use_container_width=True)

    # --- 图2: 回撤 ---
    st.subheader("② 回撤曲线")
    eq_copy = eq.copy()
    peak = np.maximum.accumulate(eq_copy["value"].values)
    eq_copy["回撤 %"] = (eq_copy["value"].values - peak) / peak * 100
    st.area_chart(eq_copy.set_index("date")["回撤 %"], height=280,
                  use_container_width=True)

    # --- 图3: 价格 + 买卖点 ---
    st.subheader("③ 价格曲线 + 买卖点标注")
    if not fc.empty:
        price_df = fc.set_index("date")[["price"]].rename(columns={"price": "指数价格"})
        if not tr.empty:
            bu = tr[tr["action"] == "BUY"].set_index("date")["price"]
            se = tr[tr["action"] == "SELL"].set_index("date")["price"]
            price_df = price_df.join(bu.rename("买入 ●"), how="outer")
            price_df = price_df.join(se.rename("卖出 ●"), how="outer")
        st.line_chart(price_df, height=340, use_container_width=True)
        st.caption(f"绿色▲买入 {len(tr[tr['action']=='BUY'])}次 · 红色▼卖出 {len(tr[tr['action']=='SELL'])}次")

    # --- 图4: 温度 + 仓位 ---
    st.subheader("④ 温度时间线 + 仓位变化")
    if not fc.empty:
        fc_copy = fc.copy()
        fc_copy.set_index("date", inplace=True)
        # 温度
        st.markdown("**温度 (0-100)** — 绿色≤30°定投区 / 红色≥70°止盈区")
        st.line_chart(fc_copy["temp"].rename("温度 °"), height=220,
                      use_container_width=True)
        # 仓位
        if "position_cap" in fc_copy.columns and "position_pct" in eq.columns:
            eq_idx = eq.set_index("date")["position_pct"].rename("实际仓位 %")
            cap = fc_copy["position_cap"].rename("建议上限")
            st.markdown("**仓位 %** — 蓝色实际仓位 / 橙色虚线建议上限")
            pos_df = pd.concat([eq_idx, cap], axis=1).ffill()
            st.line_chart(pos_df, height=240, use_container_width=True)

    # --- 明细 ---
    with st.expander("📋 全部交易明细", expanded=False):
        if not tr.empty:
            st.dataframe(tr, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
