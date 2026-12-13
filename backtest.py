"""
历史回测 —— 温度倒金字塔策略（支持宽基 + 板块自适应估值引擎）
===========================================================
v3: 引入 sector_engine，根据板块类型自动切换估值因子权重
  broad(宽基) → PE40% + PB40% + ERP20%  [原逻辑]
  finance_cycle(金融) → PB60% + PE20% + 股息率20%
  consumer(消费) → PE50% + PB30% + ROE20%
  growth(成长) → PS50% + 拥挤度50%
  cycle(周期) → PB45% + PE35% + 股息率20%

用法:
  python backtest.py --index 000300 --window 60 --mock           # Mock 沪深300
  python backtest.py --index 000947 --window 60 --mock           # Mock 中证银行 (金融周期)
  python backtest.py --index 931724 --window 60 --mock           # Mock 中证半导体 (成长)
  python backtest.py --index 000300 --window 60                   # 真实数据
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# === v3 新增: 自适应板块引擎 ===
try:
    from sector_engine import SectorTempEngine, price_based_temperature
    from config import get_sector_config, SECTOR_REGISTRY
    _HAS_SECTOR = True
except ImportError:
    _HAS_SECTOR = False

logger = logging.getLogger("backtest")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")

_CACHE = Path(__file__).parent / "_cache_backtest"
_CACHE.mkdir(exist_ok=True)


# ================================================================
# 1. 数据获取
# ================================================================

INDEX_CFG = {
    "000300": {"ak_name": "沪深300", "label": "沪深300"},
    "000905": {"ak_name": "中证500", "label": "中证500"},
    "000016": {"ak_name": "上证50", "label": "上证50"},
    "000852": {"ak_name": "中证1000", "label": "中证1000"},
}


def fetch_pe_pb(ak_name: str, force: bool = False) -> pd.DataFrame:
    """拉取乐咕乐股 PE + PB 月频，合并成单表"""
    import akshare as ak
    cache = _CACHE / f"pe_pb_{ak_name}.parquet"

    if cache.exists() and not force:
        df = pd.read_parquet(cache)
        logger.info(f"📦 PE/PB 缓存: {df.shape} 条")
        return df

    logger.info(f"📥 拉取 {ak_name} PE 历史 ...")
    pe = ak.stock_index_pe_lg(symbol=ak_name)
    logger.info(f"📥 拉取 {ak_name} PB 历史 ...")
    pb = ak.stock_index_pb_lg(symbol=ak_name)

    pe_out = pe[["日期", "指数", "滚动市盈率"]].rename(
        columns={"日期": "date", "指数": "price", "滚动市盈率": "pe"})
    pb_out = pb[["日期", "市净率"]].rename(columns={"日期": "date", "市净率": "pb"})

    df = pd.merge(pe_out, pb_out, on="date", how="inner")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=["price", "pe", "pb"])

    df.to_parquet(cache, index=False)
    logger.info(f"✅ {ak_name}: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}, {len(df)}条")
    return df


def fetch_bond_monthly(force: bool = False) -> pd.DataFrame:
    """拉 10Y 国债收益率日频 → 下采样到月末"""
    import akshare as ak
    cache = _CACHE / "bond_10y_monthly.parquet"

    if cache.exists() and not force:
        df = pd.read_parquet(cache)
        logger.info(f"📦 国债缓存: {df.shape} 条")
        return df

    logger.info("📥 拉取 10Y 国债收益率 ...")
    raw = ak.bond_zh_us_yield_em()
    df = raw[["日期", "中国国债收益率10年"]].copy()
    df.columns = ["date", "yield_10y"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna().sort_values("date").reset_index(drop=True)
    # 取每月最后一个交易日
    df = df.set_index("date").resample("ME").last().dropna().reset_index()

    df.to_parquet(cache, index=False)
    logger.info(f"✅ 国债月频: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}, {len(df)}条")
    return df


def build_backtest_dataset(index_code: str, window_months: int = 60,
                           use_mock: bool = False) -> pd.DataFrame:
    """
    合并 PE/PB + 国债 → 按月对齐 → 滚动计算历史分位 → 历史温度
    滚动窗口默认 60 个月（5年）
    use_mock=True 时跳过网络请求，用 mock 数据验证回测逻辑
    """
    if use_mock:
        logger.warning("🧪 使用 MOCK 数据验证回测逻辑（跳过网络请求）")
        return _build_mock_dataset(window_months)

    cfg = INDEX_CFG[index_code]
    # 尝试拉 PE/PB，失败则降级到价格兜底
    try:
        pe_pb = fetch_pe_pb(cfg["ak_name"])
    except Exception as e:
        logger.warning(f"⚠️ legacy PE/PB 拉取失败: {e}")
        logger.warning("🔄 降级为 build_sector_dataset (价格兜底)")
        return build_sector_dataset(index_code, window_months, use_mock=False)

    try:
        bond = fetch_bond_monthly()
    except Exception as e:
        logger.warning(f"⚠️ legacy 国债拉取失败: {e}")
        logger.warning("🔄 降级为 build_sector_dataset (价格兜底)")
        return build_sector_dataset(index_code, window_months, use_mock=False)

    # 合并
    df = pd.merge(pe_pb, bond, on="date", how="inner")
    df = df.sort_values("date").reset_index(drop=True)
    logger.info(f"🔗 合并后: {len(df)} 月, {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}")

    # --- 滚动分位计算（核心！）---
    def _rolling_pct(series: pd.Series, window: int) -> pd.Series:
        """用 pandas 把当前值混进过去 window 个月一起排名"""
        pcts = []
        for i in range(len(series)):
            if i < window - 1:
                pcts.append(np.nan)
                continue
            win = series.iloc[i - window + 1 : i + 1]
            cur = series.iloc[i]
            pcts.append(float((win <= cur).sum() / len(win) * 100))
        return pd.Series(pcts, index=series.index, name="pct")

    logger.info(f"🧮 滚动分位计算 (窗口={window_months}月) ...")
    df["pe_pct"]  = _rolling_pct(df["pe"],  window_months)
    df["pb_pct"]  = _rolling_pct(df["pb"],  window_months)

    # ERP 分位：滚动算 ERP 再算分位
    df["erp"] = 1.0 / df["pe"] - df["yield_10y"] / 100.0
    df["erp_pct"] = _rolling_pct(df["erp"], window_months)

    # 三元加权温度
    df["temp"] = df["pe_pct"] * 0.4 + df["pb_pct"] * 0.4 + df["erp_pct"] * 0.2

    # === 工程级加固 Fix 2+3: MA20 + peak + drawdown ===
    df["MA20"] = df["price"].rolling(window=min(20, len(df)), min_periods=5).mean()
    df["peak"] = df["price"].cummax()
    df["drawdown"] = (df["price"] - df["peak"]) / df["peak"] * 100

    # 仓位上限（与 strategy.py 一致）
    def _cap(t):
        if pd.isna(t): return np.nan
        if t <= 20:  return 100
        if t <= 40:  return 70
        if t <= 60:  return 40
        if t <= 80:  return 15
        return 0
    df["position_cap"] = df["temp"].apply(_cap)

    # 下一列：下月开盘价（用当月收盘价近似）
    df["next_price"] = df["price"].shift(-1)

    # 去掉有 NaN 的前 window_months 行（预热期）和最后一行（无 next_price）
    df = df.iloc[window_months-1 : -1].reset_index(drop=True)

    logger.info(f"✅ 回测数据集: {len(df)} 月, {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}")
    return df


def build_sector_dataset(index_code: str, window_months: int = 60,
                         use_mock: bool = False) -> pd.DataFrame:
    """
    v3 板块自适应数据集：用 SectorTempEngine 计算温度，自动拉价格历史
    兼容所有板块类型（宽基/金融/消费/成长/周期）
    """
    if not _HAS_SECTOR:
        logger.error("❌ sector_engine 未安装，请检查")
        sys.exit(1)

    cfg = get_sector_config(index_code)
    logger.info(f"🎯 板块自适应 | index={index_code} | category={cfg.category}")
    logger.info(f"   权重: {' + '.join(f'{f.weight:.0%}·{f.name}' for f in cfg.factors)}")

    # 1. 温度时间序列（用 SectorTempEngine）
    engine = SectorTempEngine(index_code, window_months, use_mock=use_mock)
    temp_result = engine.run()
    if len(temp_result.dates) == 0:
        logger.error("❌ 温度引擎无输出")
        sys.exit(1)

    temp_df = pd.DataFrame({
        "date": temp_result.dates,
        "temp": temp_result.temperature,
    })

    # 2. 拉价格历史（不管真实还是 Mock）
    if use_mock:
        # Mock 模式：构造合成价格
        np.random.seed(42 + hash(index_code) % 1000)
        n = len(temp_result.dates)
        t = np.linspace(0, 4 * np.pi, n)
        price = 2000 * np.exp(0.003 * t) * (1 + 0.4 * np.sin(t * 0.8))
        price = price + np.random.normal(0, price * 0.02, n)
        price_df = pd.DataFrame({
            "date": temp_result.dates,
            "price": price,
        })
    else:
        # 真实价格（用中证历史行情，所有指数都有）
        price_ser = engine.loader.fetch_price_history()
        if price_ser is None:
            # 用价格兜底温度的指数自身历史
            logger.warning("⚠️ 价格历史也失败，无法构造回测数据集")
            sys.exit(1)
        price_df = price_ser.reset_index()
        price_df.columns = ["date", "price"]
        price_df["date"] = pd.to_datetime(price_df["date"])

    # 3. 合并温度 + 价格
    df = pd.merge(temp_df, price_df, on="date", how="inner")
    df = df.sort_values("date").reset_index(drop=True)
    logger.info(f"🔗 合并后: {len(df)} 月, {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}")

    # === 工程级加固 Fix 2+3: 先算好辅助列 ===
    df["MA20"] = df["price"].rolling(window=min(20, len(df)), min_periods=5).mean()
    df["peak"] = df["price"].cummax()
    df["drawdown"] = (df["price"] - df["peak"]) / df["peak"] * 100  # 负值

    # 4. 仓位上限（同原逻辑）
    def _cap(t):
        if pd.isna(t): return np.nan
        if t <= 20:  return 100
        if t <= 40:  return 70
        if t <= 60:  return 40
        if t <= 80:  return 15
        return 0
    df["position_cap"] = df["temp"].apply(_cap)

    # 5. 下月开盘价近似（用当月收盘）
    df["next_price"] = df["price"].shift(-1)

    # 6. 去掉预热 + 最后一行
    df = df.dropna(subset=["price", "temp"]).reset_index(drop=True)
    df = df.iloc[window_months - 1 : -1].reset_index(drop=True)

    logger.info(f"✅ 板块回测数据集: {len(df)} 月, {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}")
    for w in temp_result.warnings:
        logger.info(f"   {w}")
    return df


def _build_mock_dataset(window_months: int = 60, n_years: int = 15) -> pd.DataFrame:
    """
    构造 mock 数据：用沪深300月频价格路径 + 合成 PE/PB/国债
    覆盖 2010~2025 约 180 个月，包含 2015 牛市、2018 熊市、2022-2024 下跌
    """
    np.random.seed(42)
    n = n_years * 12
    dates = pd.date_range("2010-01-31", periods=n, freq="ME")

    # 合成价格：牛市+熊市+震荡
    t = np.linspace(0, 6 * np.pi, n)
    trend = np.linspace(2800, 4000, n)
    cycle1 = 1800 * np.sin(t * 0.8)      # 大周期（2015牛、2018熊）
    cycle2 = 800 * np.sin(t * 2 + 1)     # 中周期
    noise = np.random.normal(0, 150, n)
    price = trend + cycle1 + cycle2 + noise
    price = np.maximum(price, 1800)      # 下限

    # 合成 PE（价格相关 + 噪声）
    pe_base = price / 280 + np.random.normal(0, 1.2, n)
    pe = np.maximum(pe_base, 6)

    # 合成 PB（简单关联）
    pb = pe * 0.12 + np.random.normal(0, 0.1, n)
    pb = np.maximum(pb, 0.7)

    # 合成 10Y 国债（2-4% 间波动）
    yield_10y = 3.0 + 1.0 * np.sin(t * 0.3 + 0.5) + np.random.normal(0, 0.1, n)

    df = pd.DataFrame({
        "date": dates, "price": price, "pe": pe, "pb": pb, "yield_10y": yield_10y,
    })

    # 复用同一套滚动分位 + 温度计算
    def _rolling_pct(series, window):
        pcts = []
        for i in range(len(series)):
            if i < window - 1:
                pcts.append(np.nan); continue
            win = series.iloc[i - window + 1 : i + 1]
            pcts.append(float((win <= series.iloc[i]).sum() / len(win) * 100))
        return pd.Series(pcts, index=series.index)

    df["pe_pct"] = _rolling_pct(df["pe"], window_months)
    df["pb_pct"] = _rolling_pct(df["pb"], window_months)
    df["erp"] = 1.0 / df["pe"] - df["yield_10y"] / 100.0
    df["erp_pct"] = _rolling_pct(df["erp"], window_months)
    df["temp"] = df["pe_pct"] * 0.4 + df["pb_pct"] * 0.4 + df["erp_pct"] * 0.2

    def _cap(t):
        if pd.isna(t): return np.nan
        if t <= 20:  return 100
        if t <= 40:  return 70
        if t <= 60:  return 40
        if t <= 80:  return 15
        return 0
    df["position_cap"] = df["temp"].apply(_cap)
    df["next_price"] = df["price"].shift(-1)

    df = df.iloc[window_months-1 : -1].reset_index(drop=True)
    logger.info(f"🧪 mock 数据集: {len(df)} 月")
    return df


# ================================================================
# 2. 回测引擎
# ================================================================

@dataclass
class Trade:
    date: pd.Timestamp
    action: str        # "BUY" / "SELL" / "HOLD"
    shares: float
    price: float
    cost: float        # 交易成本
    note: str = ""


def run_backtest(df: pd.DataFrame, initial_capital: float = 100_000.0,
                 trade_cost: float = 0.001) -> dict:
    """
    核心回测循环（月频）— 工程级加固版

    ✅ Fix 2 定投防枯竭（网格买入步长）:
        temp ≤ 30  且 cur_pos < cap
        AND (上一次买入不存在 OR (temp <= last_buy_temp - 5) OR (price <= last_buy_price * 0.95))
        → 买入 amount = total_value × (100-temp)/100 × 0.03   ← 从 5% 降至 3%，更细的网格

    ✅ Fix 3 移动止盈（温度+价格双因子确认）:
        temp ≥ 70  且 price < MA20（跌破20月均线）  OR  拥挤度高（mock 用 MA20 替代）
        → 卖出 20% 持仓（从 10% 提高到 20%，更果断）
    """
    capital = initial_capital
    shares  = 0.0
    trades: list[Trade] = []
    equity_curve = []

    # === Fix 2: 网格买入状态机 ===
    last_buy_temp: float | None = None     # 上一次买入温度
    last_buy_price: float | None = None    # 上一次买入价格
    total_buy_amount: float = 0.0          # 累计已投入

    # === Fix 3: 移动止盈状态机 ===
    cooldown_after_sell: int = 0           # 卖后冷却（避免追涨）
    OBSERVE_TEMP = 70.0                    # 进入观察区阈值

    for _, row in df.iterrows():
        date = row["date"]
        price = row["price"]
        temp = row["temp"]
        cap = row["position_cap"]
        ma20 = row.get("MA20")

        total_value = capital + shares * price
        equity_curve.append({"date": date, "value": total_value, "temp": temp,
                             "capital": capital, "shares": shares,
                             "position_pct": (shares * price / total_value * 100) if total_value > 0 else 0})

        if pd.isna(temp) or pd.isna(cap):
            continue

        cur_pos = (shares * price / total_value * 100) if total_value > 0 else 0

        # === Fix 2: 网格买入 ===
        # 1) 基本条件（温度 + 仓位）
        can_buy_basic = (temp <= 30) and (cur_pos < cap) and (capital > 100)
        # 2) 步长条件（温度差 ≥ 5度 OR 价格跌 ≥ 5%）
        if can_buy_basic:
            if last_buy_temp is None:
                step_ok = True
                step_reason = "首笔买入"
            else:
                temp_diff_ok = (last_buy_temp is not None and temp <= last_buy_temp - 5)
                price_drop_ok = (last_buy_price is not None and price <= last_buy_price * 0.95)
                step_ok = temp_diff_ok or price_drop_ok
                if temp_diff_ok:
                    step_reason = f"温度步长 OK ({temp:.1f}° ≤ {last_buy_temp:.1f}°-5)"
                elif price_drop_ok:
                    step_reason = f"价格步长 OK ({price:.0f} ≤ {last_buy_price*0.95:.0f})"
                else:
                    step_reason = (f"步长未达: temp {temp:.1f}° vs last {last_buy_temp:.1f}°"
                                   f" (需 -5°) 或 price {price:.0f} vs last {last_buy_price*0.95:.0f}")
            # 3) 实际买入
            if step_ok:
                multiplier = (100 - temp) / 100.0
                invest_amount = total_value * 0.03 * multiplier  # ← 3% 网格
                invest_amount = min(invest_amount, capital)
                if invest_amount > 100:
                    cost_buy = invest_amount * trade_cost
                    capital -= (invest_amount + cost_buy)
                    buy_shares = invest_amount / price
                    shares += buy_shares
                    last_buy_temp = float(temp)
                    last_buy_price = float(price)
                    total_buy_amount += invest_amount
                    trades.append(Trade(
                        date=date, action="BUY", shares=buy_shares,
                        price=price, cost=cost_buy,
                        note=(f"[网格] temp={temp:.1f} cap={cap} | "
                              f"invest={invest_amount:.0f} (3%x{multiplier:.2f}) | "
                              f"{step_reason} | last_buy_temp={last_buy_temp:.1f}")))

        # === Fix 3: 移动止盈（温度 + 价格双确认）===
        # 进入观察区：temp ≥ 70
        # 触发卖出：temp ≥ 70  AND  (price < MA20  OR  冷却=0)
        # 卖后冷却 3 个月，避免连续卖
        if cooldown_after_sell > 0:
            cooldown_after_sell -= 1

        if shares > 0 and temp >= OBSERVE_TEMP and cooldown_after_sell == 0:
            # 双因子确认
            price_below_ma = (ma20 is not None and not np.isnan(ma20) and price < ma20)
            trigger_note = f"price {price:.0f} vs MA20 {ma20:.0f}" if ma20 is not None else "MA20 不可用"

            if price_below_ma:
                # 确认触发 → 卖出 20% 持仓
                sell_pct = 0.20
                sell_shares = shares * sell_pct
                gross = sell_shares * price
                cost_sell = gross * trade_cost
                capital += (gross - cost_sell)
                shares -= sell_shares
                cooldown_after_sell = 3          # 冷却 3 个月
                # 卖出后重置买入锚点 — 下次买入可以从新温度开始
                last_buy_temp = None
                last_buy_price = None
                trades.append(Trade(
                    date=date, action="SELL", shares=sell_shares,
                    price=price, cost=cost_sell,
                    note=(f"[止盈] temp={temp:.1f} >=70 + MA20跌破 | "
                          f"sell {sell_pct*100:.0f}%={sell_shares:.0f} | {trigger_note}")))
            else:
                # 在观察区但 MA20 上方 → 持仓不动（"观察中"状态）
                pass
        elif shares > 0 and temp >= OBSERVE_TEMP and cooldown_after_sell > 0:
            # 冷却期内不追加卖出
            pass

    final_value = capital + shares * df["price"].iloc[-1]
    logger.info(f"  🛒 累计买入投入: ¥{total_buy_amount:,.0f} | "
                f"总交易次数: {len(trades)} | 冷却机制: 卖后3月")
    return {
        "final_value": final_value,
        "trades": trades,
        "equity": pd.DataFrame(equity_curve),
        "initial_capital": initial_capital,
    }


# ================================================================
# 3. 指标计算
# ================================================================

def calc_metrics(result: dict, benchmark_df: pd.DataFrame) -> dict:
    equity = result["equity"]
    initial = result["initial_capital"]
    final = result["final_value"]
    trades = result["trades"]
    dates = equity["date"]
    values = equity["value"].values

    # --- 基本收益 ---
    total_ret = (final - initial) / initial
    n_years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    cagr = (final / initial) ** (1 / n_years) - 1 if n_years > 0 else np.nan

    # --- 基准 Buy&Hold ---
    bench_start = benchmark_df["price"].iloc[0]
    bench_final = benchmark_df["price"].iloc[-1]
    bench_ret = (bench_final / bench_start) - 1
    bench_cagr = bench_final ** (1 / n_years) / bench_start ** (1 / n_years) - 1 if n_years > 0 else np.nan

    # --- 最大回撤 ---
    peak = np.maximum.accumulate(values)
    dd = (values - peak) / peak
    max_dd = dd.min()
    max_dd_idx = int(np.argmin(dd))
    # 找峰值位置
    peak_idx = int(np.argmax(values[:max_dd_idx + 1])) if max_dd_idx > 0 else 0
    max_dd_start = dates.iloc[peak_idx] if peak_idx < len(dates) else dates.iloc[0]
    max_dd_end   = dates.iloc[max_dd_idx]

    # --- 夏普比率（月频 → 年化）---
    rets = pd.Series(values).pct_change().dropna()
    sharpe = (rets.mean() / rets.std()) * np.sqrt(12) if rets.std() > 0 else np.nan

    # --- 胜率（按交易次数）---
    closed_trades = []
    # 简化：统计每次 BUY 后到下一次 SELL 的盈亏
    # 更简单：统计 SELL 次数（每笔 sell 对应一次已实现盈亏）
    n_sell = sum(1 for t in trades if t.action == "SELL")
    n_buy = sum(1 for t in trades if t.action == "BUY")

    return {
        "initial_capital": f"{initial:,.0f}",
        "final_value": f"{final:,.0f}",
        "strategy_total_ret": f"{total_ret*100:.1f}%",
        "benchmark_total_ret": f"{bench_ret*100:.1f}%",
        "excess_ret":          f"{(total_ret-bench_ret)*100:.1f}%",
        "n_years": f"{n_years:.1f}",
        "cagr": f"{cagr*100:.2f}%",
        "bench_cagr": f"{bench_cagr*100:.2f}%",
        "max_drawdown": f"{max_dd*100:.1f}%",
        "max_dd_start": str(max_dd_start.date()) if hasattr(max_dd_start, 'date') else str(max_dd_start),
        "max_dd_end":   str(max_dd_end.date())   if hasattr(max_dd_end, 'date')   else str(max_dd_end),
        "sharpe": f"{sharpe:.2f}",
        "n_buys": n_buy,
        "n_sells": n_sell,
    }


# ================================================================
# 入口
# ================================================================

def main():
    p = argparse.ArgumentParser()
    # 指数不再限制为 choices，接受任意板块代码
    p.add_argument("--index", default="000300",
                   help="指数代码（宽基 000300/000905/000852, 板块 000947/000945/931724 等）")
    p.add_argument("--window", type=int, default=60, help="滚动分位窗口(月)")
    p.add_argument("--capital", type=float, default=100_000.0)
    p.add_argument("--cost", type=float, default=0.001, help="单边交易成本")
    p.add_argument("--force", action="store_true")
    p.add_argument("--mock", action="store_true",
                   help="跳过网络请求，用合成数据验证回测逻辑")
    p.add_argument("--legacy", action="store_true",
                   help="使用旧版固定 PE40+PB40+ERP20 权重逻辑（仅限宽基）")
    args = p.parse_args()

    # v3: 自动选择引擎
    if args.legacy or args.index in INDEX_CFG:
        label = INDEX_CFG.get(args.index, {}).get("label", args.index)
        logger.info(f"🏁 旧版固定权重模式 | {label}")
        df = build_backtest_dataset(args.index, args.window, use_mock=args.mock)
    elif _HAS_SECTOR:
        cfg = get_sector_config(args.index)
        logger.info(f"🏁 v3 板块自适应回测 | index={args.index} | category={cfg.category}")
        df = build_sector_dataset(args.index, args.window, use_mock=args.mock)
    else:
        logger.error("❌ 未知指数且 sector_engine 不可用")
        sys.exit(1)

    label = INDEX_CFG.get(args.index, {}).get("label",
             get_sector_config(args.index).category if _HAS_SECTOR else args.index)

    # 回测
    result = run_backtest(df, args.capital, args.cost)

    # 指标
    metrics = calc_metrics(result, df)

    # --- 打印 ---
    logger.info("\n" + "=" * 60)
    logger.info(f"📊 回测结果 — {label} ({args.index})")
    logger.info("=" * 60)
    for k, v in metrics.items():
        logger.info(f"  {k:<20}: {v}")
    logger.info(f"\n  总交易次数: {len(result['trades'])}")
    for t in result["trades"][:10]:
        logger.info(f"    {t.date.date()}  {t.action:5}  {t.shares:>8.0f}份  @{t.price:>7.2f}  cost={t.cost:>8.2f}  {t.note[:40] if t.note else ''}")
    if len(result["trades"]) > 10:
        logger.info(f"    ... 还有 {len(result['trades'])-10} 笔")

    # 保存 equity curve 供阶段2画图
    out = Path(__file__).parent / "backtest_output"
    out.mkdir(exist_ok=True)
    result["equity"].to_parquet(out / f"equity_{args.index}_w{args.window}.parquet", index=False)
    pd.DataFrame(result["trades"]).to_parquet(out / f"trades_{args.index}_w{args.window}.parquet", index=False)
    df.to_parquet(out / f"factor_{args.index}_w{args.window}.parquet", index=False)
    logger.info(f"\n💾 已保存到 {out}/")

    return metrics


if __name__ == "__main__":
    main()
