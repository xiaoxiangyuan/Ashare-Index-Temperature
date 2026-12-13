"""
回测可视化 —— 4 图合成一页 PNG
================================
python backtest_plot.py
自动读取 backtest_output/ 下最新的 parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

for fnt in ["Microsoft YaHei", "SimHei", "PingFang SC"]:
    plt.rcParams["font.sans-serif"] = [fnt]; break
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).parent / "backtest_output"
FIG = Path(__file__).parent / "backtest_figures"
FIG.mkdir(exist_ok=True)


def load():
    eqs = sorted(OUT.glob("equity_*.parquet"))
    trs = sorted(OUT.glob("trades_*.parquet"))
    fcs = sorted(OUT.glob("factor_*.parquet"))
    if not eqs: print("❌ 先跑 backtest.py"); sys.exit(1)
    eq = pd.read_parquet(eqs[-1])
    tr = pd.read_parquet(trs[-1]) if trs else pd.DataFrame()
    fc = pd.read_parquet(fcs[-1]) if fcs else pd.DataFrame()
    eq["date"] = pd.to_datetime(eq["date"])
    if not tr.empty: tr["date"] = pd.to_datetime(tr["date"])
    if not fc.empty: fc["date"] = pd.to_datetime(fc["date"])
    return eq, tr, fc


def main():
    eq, tr, fc = load()
    print(f"📦 equity {len(eq)} | trades {len(tr)} | factor {len(fc)}")

    # --- 指标 ---
    v = eq["value"].values; d = eq["date"]
    init, final = v[0], v[-1]
    ny = (d.iloc[-1] - d.iloc[0]).days / 365.25
    tot_ret = final/init - 1
    cagr = final ** (1/ny) / init ** (1/ny) - 1
    peak = np.maximum.accumulate(v)
    dd = (v - peak) / peak * 100
    mdd = dd.min()
    mi = int(np.argmin(dd))
    pi = int(np.argmax(v[:mi+1])) if mi>0 else 0
    rr = pd.Series(v).pct_change().dropna()
    sharpe = (rr.mean()/rr.std())*np.sqrt(12) if rr.std()>0 else np.nan
    bench_ret = (fc["price"].iloc[-1]/fc["price"].iloc[0]-1) if not fc.empty else 0.0

    # --- 画布 3×2 ---
    fig = plt.figure(figsize=(18, 20))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1.2, 1.6],
                          hspace=0.42, wspace=0.28)
    ax_eq = fig.add_subplot(gs[0, 0])
    ax_dd = fig.add_subplot(gs[0, 1])
    ax_tr = fig.add_subplot(gs[1, :])
    ax_t  = fig.add_subplot(gs[2, 0])
    ax_p  = fig.add_subplot(gs[2, 1], sharex=ax_t)

    # 标题（含核心指标）
    fig.suptitle(
        f"A股指数温度策略回测  (沪深300 mock 15年·月频)\n"
        f"策略 {tot_ret*100:+.1f}%  |  CAGR {cagr*100:+.2f}%  |  "
        f"MaxDD {mdd:.1f}% ({d.iloc[pi].date()}→{d.iloc[mi].date()})  |  "
        f"Sharpe {sharpe:.2f}  |  Buy&Hold {bench_ret*100:+.1f}%",
        fontsize=16, fontweight="bold", y=0.98,
    )

    fmt_date = lambda ax: (ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m")),
                           ax.xaxis.set_major_locator(mdates.YearLocator()))

    # ---- ① 资金曲线 ----
    strat = v / init
    bench = (fc["price"].values / fc["price"].iloc[0]) if not fc.empty else np.ones_like(strat)
    bench_d = fc["date"] if not fc.empty else d
    ax_eq.plot(d, strat, color="#1d4ed8", lw=2.2, label=f"策略 ×{strat[-1]:.2f}")
    ax_eq.plot(bench_d, bench, color="#9ca3af", lw=1.6, ls="--", alpha=0.85,
               label=f"Buy&Hold ×{bench[-1]:.2f}")
    ax_eq.fill_between(d, 1, strat, where=strat>=1, color="#16a34a", alpha=0.15)
    ax_eq.fill_between(d, 1, strat, where=strat<1, color="#dc2626", alpha=0.15)
    ax_eq.axhline(1, color="#6b7280", lw=0.8, ls=":")
    ax_eq.set_title("① 资金曲线 vs Buy&Hold", fontweight="bold")
    ax_eq.set_ylabel("净值 (起点=1.0)")
    ax_eq.legend(loc="upper left"); ax_eq.grid(alpha=0.3)
    fmt_date(ax_eq)

    # ---- ② 回撤 ----
    ax_dd.fill_between(d, dd, 0, color="#dc2626", alpha=0.35, edgecolor="#b91c1c", lw=0.6)
    ax_dd.scatter(d.iloc[mi], mdd, color="#991b1b", s=60, zorder=5)
    ax_dd.annotate(f"最大回撤 {mdd:.1f}%\n{d.iloc[pi].date()} → {d.iloc[mi].date()}",
                   xy=(d.iloc[mi], mdd),
                   xytext=(d.iloc[mi] - pd.DateOffset(months=30), mdd*0.75),
                   fontsize=9, color="#991b1b", fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color="#991b1b"))
    ax_dd.set_title("② 回撤曲线", fontweight="bold")
    ax_dd.set_ylabel("回撤 (%)")
    ax_dd.grid(alpha=0.3); fmt_date(ax_dd)

    # ---- ③ 买卖散点 ----
    if not fc.empty:
        ax_tr.plot(fc["date"], fc["price"], color="#475569", lw=1.2, alpha=0.85, label="指数价格")
        if not tr.empty:
            bu = tr[tr["action"]=="BUY"]
            se = tr[tr["action"]=="SELL"]
            ax_tr.scatter(bu["date"], bu["price"], color="#16a34a", marker="^", s=70, zorder=5, label=f"买入 {len(bu)}次")
            ax_tr.scatter(se["date"], se["price"], color="#dc2626", marker="v", s=70, zorder=5, label=f"卖出 {len(se)}次")
        ax_tr.set_title("③ 价格曲线 + 买卖点", fontweight="bold")
        ax_tr.set_ylabel("指数点位")
        ax_tr.legend(loc="upper left"); ax_tr.grid(alpha=0.3)
        fmt_date(ax_tr)

    # ---- ④ 温度 ----
    if not fc.empty:
        ax_t.plot(fc["date"], fc["temp"].values, color="#7c3aed", lw=1.8, label="温度 (0-100)")
        ax_t.fill_between(fc["date"], 0, fc["temp"].values,
                          where=(fc["temp"].values <= 30), color="#16a34a", alpha=0.18)
        ax_t.fill_between(fc["date"], fc["temp"].values, 100,
                          where=(fc["temp"].values >= 70), color="#dc2626", alpha=0.18)
        ax_t.axhline(30, color="#16a34a", ls="--", lw=0.8, alpha=0.6)
        ax_t.axhline(70, color="#dc2626", ls="--", lw=0.8, alpha=0.6)
        ax_t.set_ylim(0, 100)
        ax_t.set_title("④ 温度时间线", fontweight="bold")
        ax_t.set_ylabel("温度 °")
        ax_t.legend(loc="upper left", fontsize=9); ax_t.grid(alpha=0.3)
        fmt_date(ax_t)

    # ---- ⑤ 仓位 ----
    if "position_pct" in eq.columns:
        ax_p.plot(eq["date"], eq["position_pct"], color="#2563eb", lw=1.8, label="实际仓位 %")
        ax_p.fill_between(eq["date"], 0, eq["position_pct"], color="#2563eb", alpha=0.12)
        if "position_cap" in fc.columns:
            ax_p.plot(fc["date"], fc["position_cap"].values, color="#f59e0b",
                      lw=1.2, ls="--", alpha=0.75, label="建议上限")
        ax_p.set_ylim(0, 105)
        ax_p.set_title("⑤ 实际仓位 vs 建议上限", fontweight="bold")
        ax_p.set_ylabel("仓位 %")
        ax_p.legend(loc="upper left", fontsize=9); ax_p.grid(alpha=0.3)
        fmt_date(ax_p)

    out = FIG / "backtest_result.png"
    plt.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\n✅ 已保存: {out}")


if __name__ == "__main__":
    main()
