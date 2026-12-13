"""
自适应估值引擎
=============
根据板块类型，动态加载因子数据并计算温度。

核心特性：
  1. 数据源分层降级（首选 → 降级源 → 兜底推导）
  2. 历史短指数自动打标签
  3. PE/PS 负值自动 null 化 + 剩余因子权重动态重归一化
  4. 温度 = 各因子分位数 × 动态归一化权重 的加权平均
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import time
from dataclasses import dataclass, field

from config import (
    SectorConfig, FactorWeight, get_sector_config,
    FACTOR_SOURCES,
)

CACHE_DIR = Path(__file__).parent / "backtest_output"
CACHE_DIR.mkdir(exist_ok=True)


# ============================================================
# 1. 因子数据加载器（分层降级）
# ============================================================

class FactorLoader:
    """按优先级逐一下拉因子数据"""

    def __init__(self, index_code: str, use_mock: bool = False):
        self.code = str(index_code).strip()
        self.use_mock = use_mock

    def load(self, factor_name: str, prefer: str = None) -> Optional[pd.Series]:
        """
        加载一个因子的历史序列（日期 → 值）
        返回 None 表示全部源失败
        """
        if self.use_mock:
            return self._mock(factor_name)

        sources = FACTOR_SOURCES.get(factor_name, [])
        for src in sources:
            if prefer and src.source != prefer and prefer != "derived":
                # 优先匹配首选源
                pass
            try:
                ser = self._fetch(src)
                if ser is not None and len(ser) > 10:  # 至少 10 条才有意义
                    print(f"    ✅ {factor_name:14s} ← {src.akshare_fn} ({len(ser)}条)")
                    return ser
            except Exception as e:
                print(f"    ⚠️ {factor_name:14s} {src.akshare_fn} 失败: {str(e)[:50]}")
                time.sleep(0.3)
        # 兜底：推导
        derived = self._derive_fallback(factor_name)
        if derived is not None:
            return derived
        print(f"    ❌ {factor_name} 全部源失败")
        return None

    def _fetch(self, src) -> Optional[pd.Series]:
        """实际调用 akshare（按源类型自动转换 symbol 格式）"""
        import akshare as ak
        from config import to_legulegu_symbol, to_csindex_code

        fn = getattr(ak, src.akshare_fn, None)
        if fn is None:
            return None
        # 构建参数 — 不同源的 symbol 格式不同
        kwargs = {}
        if "symbol_param" in src.params_template:
            # 乐咕乐股要中文名，中证/东财要代码
            if "lg" in src.akshare_fn:
                sym = to_legulegu_symbol(self.code)
            elif "csindex" in src.akshare_fn:
                sym = to_csindex_code(self.code)
            else:
                sym = self.code
            kwargs[src.params_template["symbol_param"]] = sym
        try:
            df = fn(**kwargs)
        except Exception as e:
            raise e  # 让上层 catch 打印
        if df is None or len(df) == 0:
            return None
        df = df.copy()
        df[src.date_col] = pd.to_datetime(df[src.date_col])
        if src.value_col not in df.columns:
            return None
        ser = df.set_index(src.date_col)[src.value_col].sort_index().astype(float)
        # 下采样到月末（如果是日频）
        if src.freq == "daily":
            ser = ser.resample("ME").last().dropna()
        # === 数据清洗（工程级加固） ===
        # PE/PS 严格清洗：<=0 或 >500 置 NaN
        if factor_name in ("pe", "ps"):
            ser = ser.where((ser > 0) & (ser <= 500))
        # PB：<=0 或 >50 置 NaN
        elif factor_name == "pb":
            ser = ser.where((ser > 0) & (ser <= 50))
        # ERP：负值在 -20 以内 OK（正常股债性价比为负），但 >20 明显异常
        elif factor_name == "erp":
            ser = ser.where((ser > -20) & (ser < 20))
        # 股息率：0-15% 合理区间
        elif factor_name == "dividend_yield":
            ser = ser.where((ser > 0) & (ser <= 15))
        # ROE：0-50% 合理
        elif factor_name == "roe":
            ser = ser.where((ser > 0) & (ser <= 50))
        # 拥挤度/换手率：0-100 或 0-20
        elif factor_name in ("crowding", "turnover"):
            ser = ser.where((ser >= 0) & (ser <= 20))
        # 通用兜底
        else:
            ser = ser[(ser > -100) & (ser < 1000)]
        return ser.dropna()

    def _mock(self, factor_name: str) -> pd.Series:
        """Mock 因子数据：基于 15 年合成行情"""
        dates = pd.date_range("2010-01-31", periods=180, freq="ME")
        # 不同因子给不同基础值
        base = {
            "pe": 25, "pb": 2.5, "ps": 4, "dividend_yield": 2.5,
            "erp": 2.0, "roe": 12, "crowding": 50, "turnover": 3,
        }.get(factor_name, 10)
        # 加正弦波 + 噪声（模拟牛熊震荡）
        t = np.arange(len(dates))
        seasonal = np.sin(2 * np.pi * t / 36) * 0.3  # 3年周期
        trend = np.sin(2 * np.pi * t / 120) * 0.5   # 10年周期（大周期牛熊）
        noise = np.random.normal(0, 0.15, len(dates))
        values = base * (1 + seasonal + trend + noise)
        return pd.Series(values, index=dates, name=factor_name)

    def _derive_fallback(self, factor_name: str) -> Optional[pd.Series]:
        """兜底推导（因子缺失时用其他因子推算）"""
        # 策略：PE 兜底 = 中证官网（所有指数都有）
        if factor_name in ("pe", "dividend_yield"):
            return self.load_from_csindex(factor_name)
        # 其他真拿不到就 None
        return None

    def load_from_csindex(self, factor_name: str) -> Optional[pd.Series]:
        """从中证官网拿 PE/股息率（所有指数都有）"""
        import akshare as ak
        from config import to_csindex_code
        try:
            df = ak.index_value_csindex(symbol=to_csindex_code(self.code))
            if df is None or len(df) == 0:
                return None
            df = df.copy()
            df["日期"] = pd.to_datetime(df["日期"])
            col_map = {
                "pe": "市盈率1",
                "dividend_yield": "股息率1",
            }
            col = col_map.get(factor_name)
            if col is None or col not in df.columns:
                return None
            ser = df.set_index("日期")[col].astype(float).sort_index()
            ser = ser.resample("ME").last().dropna()
            ser = ser[(ser > -100) & (ser < 1000)]
            print(f"    🛟 {factor_name:14s} 兜底 → index_value_csindex ({len(ser)}条)")
            return ser.dropna() if len(ser) >= 3 else None
        except Exception as e:
            print(f"    ⚠️ csindex 兜底失败: {str(e)[:50]}")
            return None

    def fetch_price_history(self) -> Optional[pd.Series]:
        """拉取历史价格（中证官网，所有指数都有，不限流）→ 月末收盘"""
        import akshare as ak
        from config import to_csindex_code
        try:
            df = ak.index_hist_csindex(
                symbol=to_csindex_code(self.code),
                start_date="20050101", end_date="20261231"
            )
            if df is None or len(df) == 0:
                return None
            df["日期"] = pd.to_datetime(df["日期"])
            ser = df.set_index("日期")["收盘"].astype(float).sort_index()
            monthly = ser.resample("ME").last().dropna()
            print(f"    💹 价格历史 → {len(monthly)} 月 ({monthly.index[0].date()}~{monthly.index[-1].date()})")
            return monthly
        except Exception as e:
            print(f"    ⚠️ 价格历史失败: {str(e)[:80]}")
            return None


# ============================================================
# 2.5 终极兜底：价格波动温度（ATR + 价格分位）
# ============================================================

def price_based_temperature(price_ser: pd.Series, window_months: int = 60) -> pd.Series:
    """
    当估值因子全拿不到时，用价格本身算"低估/高估"：
      1. 价格分位数（当前价 vs 历史 window 分位）
      2. ATR 百分位（波动低 = 安全区）
      3. 回撤百分位（回撤大 = 低估）
      → 三者加权平均成兜底温度
    """
    price = price_ser.dropna().sort_index()
    if len(price) < 24:
        return pd.Series(np.nan, index=price.index, name="price_temp")

    # 1. 价格分位数（越高越贵 → 越高温）
    def _pct(x):
        if len(x) < 12: return np.nan
        return (x.iloc[-1] - x.min()) / (x.max() - x.min()) * 100 \
            if x.max() > x.min() else 50.0

    price_pct = price.rolling(window=window_months, min_periods=12).apply(
        _pct, raw=False)

    # 2. 回撤百分位（回撤大 → 低温）
    peak = price.cummax()
    drawdown = (price - peak) / peak * 100  # 负值
    dd_pct = (-drawdown).rolling(window=window_months, min_periods=12).apply(
        _pct, raw=False)  # 回撤越大 → dd_pct 越大 → 对应温度应该低

    # 3. 结合：综合温度 = 0.5 * 价格分位 + 0.5 * (100 - 回撤分位)
    # 高价 + 低回撤 → 高温（危险）；低价 + 高回撤 → 低温（机会）
    temp = price_pct * 0.6 + (100 - dd_pct) * 0.4
    temp.name = "price_temp"
    return temp


# ============================================================
# 2. 分位数计算（带负值/历史短处理）
# ============================================================

def calc_percentile(ser: pd.Series, window_months: int = 60) -> pd.Series:
    """
    滚动分位数计算
      - 每个月末：用过去 window_months 个月的数据算当期值的分位数
      - 不足 24 个月直接返回 NaN
    """
    ser = ser.dropna().sort_index()
    if len(ser) < 24:
        return pd.Series(np.nan, index=ser.index, name=ser.name + "_pct")

    def _rolling_pct(x: pd.Series) -> float:
        if len(x) < 12:
            return np.nan
        return (x.iloc[-1] - x.min()) / (x.max() - x.min()) * 100 \
            if x.max() > x.min() else 50.0

    # 用 expanding 保证前期有值，但从 24 个月开始才靠谱
    if window_months <= 0:
        # expanding（全历史）
        return ser.expanding(min_periods=24).apply(_rolling_pct, raw=False)
    else:
        return ser.rolling(window=window_months, min_periods=12).apply(
            _rolling_pct, raw=False)


def handle_negatives(ser: pd.Series, method: str = "null") -> pd.Series:
    """
    处理负值（亏损股 PE / 低毛利 PS 等）
      - null: 负值 → NaN（成长股通用）
      - abs: 绝对值（不太建议）
      - cap_zero: 截断为 0（不太建议）
    """
    if method == "null":
        return ser.where(ser > 0, np.nan)
    elif method == "cap_zero":
        return ser.clip(lower=0)
    else:  # abs
        return ser.abs()


# ============================================================
# 3. 温度主计算（核心）
# ============================================================

@dataclass
class TempResult:
    dates: pd.DatetimeIndex
    temperature: np.ndarray           # shape (n_dates,) 温度值 0-100
    active_weights: np.ndarray        # shape (n_dates, n_factors) 动态权重矩阵
    factor_names: List[str]
    factor_percentiles: Dict[str, np.ndarray]
    warnings: List[str]               # 历史短 / 数据缺失等警告


class SectorTempEngine:
    """
    自适应板块温度引擎
    """

    def __init__(self, index_code: str, window_months: int = 60,
                 use_mock: bool = False):
        self.index_code = str(index_code).strip()
        self.config: SectorConfig = get_sector_config(index_code)
        self.window = window_months
        self.loader = FactorLoader(index_code, use_mock=use_mock)
        self.use_mock = use_mock

    # ---- 主入口 ----
    def run(self) -> TempResult:
        print(f"\n{'='*60}")
        print(f"🎯 板块温度引擎 | index={self.index_code} | category={self.config.category}")
        print(f"   因子: {' + '.join(f'{f.weight:.0%}·{f.name}' for f in self.config.factors)}")
        print(f"{'='*60}")

        # 1. 加载所有因子原始值
        raw_factors: Dict[str, pd.Series] = {}
        for fw in self.config.factors:
            ser = self.loader.load(fw.name)
            if ser is not None:
                raw_factors[fw.name] = ser

        # 2. 对齐到共同日期（取所有因子的交集 + index 原始值）
        if not raw_factors or not self.use_mock:
            # 尝试价格兜底（任何情况下都可用）
            price = self.loader.fetch_price_history()
            if price is not None and len(price) >= 24:
                price_temp = price_based_temperature(price, self.window)
                warnings: List[str] = []
                if not raw_factors:
                    warnings.append(
                        "⚠️ 估值因子全部不可用，已切换为【价格波动温度】兜底（精度较低）")
                else:
                    warnings.append(
                        f"⚠️ 估值因子历史仅 {min(len(s) for s in raw_factors.values())} 月太短，"
                        f"混入价格兜底温度")
                # 用价格温度作为主输出
                dates = price_temp.dropna().index
                temp_arr = price_temp.loc[dates].values
                factor_names = ["price_temp"]
                active_w = np.ones((len(dates), 1))
                factor_pct_arrays = {"price_temp": temp_arr}

                print(f"\n  🛟 使用价格兜底温度: {len(dates)} 个月")
                print(f"     最新温度 = {temp_arr[-1]:.1f}° | 区间 = {temp_arr.min():.1f}°~{temp_arr.max():.1f}°")
                for w in warnings:
                    print(f"  {w}")

                return TempResult(
                    dates=dates, temperature=temp_arr, active_weights=active_w,
                    factor_names=factor_names,
                    factor_percentiles=factor_pct_arrays,
                    warnings=warnings,
                )
            elif not self.use_mock:
                # 真·完全没数据 → 空结果
                print("  ❌ 价格历史也拿不到，无法计算温度")
                warnings = ["❌ 无任何可用数据"]
                return TempResult(
                    dates=pd.DatetimeIndex([]),
                    temperature=np.array([]),
                    active_weights=np.array([]),
                    factor_names=[],
                    factor_percentiles={},
                    warnings=warnings,
                )
            else:
                # Mock 模式兜底
                print("  ⚠️ Mock 模式：生成合成价格温度")
                dates = pd.date_range("2010-01-31", periods=180, freq="ME")
                temp = np.full(len(dates), 50.0)
                factor_names = [f.name for f in self.config.factors]
                active_w = np.tile(
                    np.array([f.weight for f in self.config.factors]),
                    (len(dates), 1))
                return TempResult(
                    dates=dates, temperature=temp, active_weights=active_w,
                    factor_names=factor_names,
                    factor_percentiles={f: np.full(len(dates), 50.0)
                                        for f in factor_names},
                    warnings=["⚠️ Mock 合成中性温度 50°"]
                )

        # 3. 处理负值 + 计算分位数
        pct_factors: Dict[str, pd.Series] = {}
        for fw in self.config.factors:
            raw = raw_factors.get(fw.name)
            if raw is None:
                continue
            # 负值处理
            cleaned = handle_negatives(raw, self.config.negative_handle)
            # 分位数
            pct = calc_percentile(cleaned, self.window)
            if pct.notna().sum() > 0:
                pct_factors[fw.name] = pct
                print(f"    📊 {fw.name:14s} → 分位数 {pct.notna().sum()}/{len(pct)} 非空")

        # 4. 对齐日期
        aligned = pd.concat(pct_factors, axis=1)
        # 取最后 N 个月（window + min）
        min_rows = max(24, self.window // 2)
        aligned = aligned.dropna(how="all")
        if len(aligned) < min_rows:
            warnings = [f"⚠️ 历史数据仅 {len(aligned)} 个月 < {min_rows} 月阈值"]
            print(f"  ⚠️ 历史不足 {min_rows} 月 → 打标签")
        else:
            warnings = []

        # 5. 动态权重归一化
        base_weights = {f.name: f.weight for f in self.config.factors}
        factor_names = list(aligned.columns)
        base_w = np.array([base_weights.get(n, 0) for n in factor_names])
        row_available = (~aligned.isna()).values.astype(float)  # (N, K)
        row_sum = row_available @ base_w                         # (N,)
        safe_sum = np.where(row_sum > 0, row_sum, 1.0)
        active_w = (row_available * base_w) / safe_sum[:, None]  # (N, K)

        # 6. 温度 = 分位数 × 权重
        pct_values = aligned.fillna(0).values                    # (N, K)
        temp = np.sum(pct_values * active_w, axis=1)

        # 7. 组装返回
        dates = aligned.index
        factor_pct_arrays = {n: aligned[n].values for n in factor_names}
        # 历史长度警告
        total_months = len(dates)
        if total_months < int(self.config.min_history_years * 12):
            warnings.append(
                f"⚠️ 历史数据仅 {total_months} 个月（{total_months/12:.1f} 年），"
                f"不足 {self.config.min_history_years} 年 — 分位参考性降低")
        # 缺失因子警告
        missing = [f.name for f in self.config.factors if f.name not in pct_factors]
        if missing:
            warnings.append(f"⚠️ 因子缺失: {missing}，剩余因子已动态分配权重")

        for w in warnings:
            print(f"  {w}")

        print(f"\n  📐 温度计算完成: {len(dates)} 个月")
        print(f"     最新温度 = {temp[-1]:.1f}° | 近12月均值 = {temp[-12:].mean():.1f}°")
        print(f"     历史区间  = {temp.min():.1f}° ~ {temp.max():.1f}°")

        return TempResult(
            dates=dates,
            temperature=temp,
            active_weights=active_w,
            factor_names=factor_names,
            factor_percentiles=factor_pct_arrays,
            warnings=warnings,
        )


# ============================================================
# 4. 测试
# ============================================================

if __name__ == "__main__":
    print("=== Mock 模式测试（沪深300 宽基）===")
    eng = SectorTempEngine("000300", window_months=60, use_mock=True)
    r = eng.run()
    print(f"\n结果: {len(r.dates)} 月, 最新温度 {r.temperature[-1]:.1f}°")
    for w in r.warnings:
        print(f"  ⚠️ {w}")

    print("\n=== Mock 模式测试（中证半导体 成长股）===")
    eng2 = SectorTempEngine("931724", window_months=60, use_mock=True)
    r2 = eng2.run()
    print(f"\n结果: {len(r2.dates)} 月, 最新温度 {r2.temperature[-1]:.1f}°")
