"""
升级版增强数据源
================
- 10Y 国债收益率  ✅ bond_zh_us_yield_em（2002~至今 日频）
- 指数股息率历史 ⚠️ stock_a_gxl_lg（乐咕乐股，失败则降级）
- ETF 换手率     ⚠️ fund_etf_hist_em（东方财富，限流则降级）
每个接口独立 try-except，失败直接返回 None，**不阻塞主链路**。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).parent / "_cache_plus"
_CACHE_DIR.mkdir(exist_ok=True)


# ================================================================
# 1. 10Y 国债收益率（已稳定，parquet 缓存）
# ================================================================

def fetch_bond_10y_yield(force_refresh: bool = False) -> pd.DataFrame:
    """中国 10Y 国债收益率日频，columns: ['date', 'yield_10y_pct']"""
    try:
        import akshare as ak
    except ImportError:
        raise RuntimeError("pip install akshare")

    cache = _CACHE_DIR / "bond_10y.parquet"

    if not force_refresh and cache.exists():
        try:
            df = pd.read_parquet(cache)
            last_date = df["date"].max()
            today = pd.Timestamp.now().normalize()
            if (today - last_date).days <= 3:
                logger.info(f"📦 10Y国债收益率(缓存): {last_date.date()}, {len(df)}条")
                return df
        except Exception as e:
            logger.debug(f"缓存读取失败: {e}")

    logger.info("📥 拉取 10Y 国债收益率全历史 ...")
    raw = ak.bond_zh_us_yield_em()
    df = raw[["日期", "中国国债收益率10年"]].copy()
    df.columns = ["date", "yield_10y_pct"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["yield_10y_pct"]).sort_values("date").reset_index(drop=True)

    try:
        df.to_parquet(cache, index=False)
    except Exception as e:
        logger.debug(f"写缓存失败: {e}")

    logger.info(f"✅ 10Y国债: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}, {len(df)}条, 最新={df['yield_10y_pct'].iloc[-1]:.3f}%")
    return df


# ================================================================
# 2. 股息率历史分位（乐咕乐股 stock_a_gxl_lg）
# ================================================================

def fetch_dividend_yield(
    gxl_name: str,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """
    拉取指数股息率历史
    columns: ['date', 'dividend_yield_pct']
    失败返回 None（不抛异常）
    """
    try:
        import akshare as ak
    except ImportError:
        return None

    cache = _CACHE_DIR / f"gxl_{gxl_name}.parquet"

    if not force_refresh and cache.exists():
        try:
            df = pd.read_parquet(cache)
            last_date = df["date"].max()
            today = pd.Timestamp.now().normalize()
            if (today - last_date).days <= 3:
                return df
        except Exception:
            pass

    try:
        logger.info(f"📥 股息率 {gxl_name} ...")
        raw = ak.stock_a_gxl_lg(symbol=gxl_name)
        # 乐咕乐股列名可能是: ['日期', '股息率(%)'] 或类似
        if raw is None or len(raw) == 0:
            logger.warning(f"  ⚠️ 股息率 {gxl_name}: 返回空数据")
            return None

        # 自动识别日期列和股息率列
        date_col = [c for c in raw.columns if "日期" in str(c) or "date" in str(c).lower()][0]
        val_col = [c for c in raw.columns if "股息率" in str(c)][0]

        df = raw[[date_col, val_col]].copy()
        df.columns = ["date", "dividend_yield_pct"]
        df["date"] = pd.to_datetime(df["date"])
        df["dividend_yield_pct"] = pd.to_numeric(df["dividend_yield_pct"], errors="coerce")
        df = df.dropna().sort_values("date").reset_index(drop=True)

        if len(df) < 50:
            logger.warning(f"  ⚠️ 股息率 {gxl_name}: 仅 {len(df)} 条，跳过缓存")
            return None

        try:
            df.to_parquet(cache, index=False)
        except Exception:
            pass

        logger.info(f"  ✅ 股息率 {gxl_name}: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}, {len(df)}条")
        return df

    except Exception as e:
        logger.warning(f"  ⚠️ 股息率 {gxl_name} 拉取失败: {str(e)[:80]}（降级）")
        return None


# ================================================================
# 3. ETF 换手率 → 拥挤度代理（东方财富 fund_etf_hist_em）
# ================================================================

def fetch_etf_turnover(
    etf_code: str,
    years: int = 5,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """
    ETF 日线换手率历史 → 拥挤度代理
    columns: ['date', 'turnover_pct', 'amount']
    失败返回 None（不抛异常）
    """
    try:
        import akshare as ak
    except ImportError:
        return None

    cache = _CACHE_DIR / f"etf_{etf_code}.parquet"

    if not force_refresh and cache.exists():
        try:
            df = pd.read_parquet(cache)
            last_date = df["date"].max()
            today = pd.Timestamp.now().normalize()
            if (today - last_date).days <= 3:
                return df
        except Exception:
            pass

    try:
        start = (pd.Timestamp.now() - pd.Timedelta(days=years * 365)).strftime("%Y%m%d")
        end = pd.Timestamp.now().strftime("%Y%m%d")

        logger.info(f"📥 ETF换手率 {etf_code} ({years}年) ...")
        raw = ak.fund_etf_hist_em(
            symbol=etf_code, period="daily",
            start_date=start, end_date=end, adjust="qfq",
        )

        if raw is None or len(raw) == 0:
            logger.warning(f"  ⚠️ ETF {etf_code}: 返回空")
            return None

        # 找列
        date_col = [c for c in raw.columns if "日期" in str(c)][0]
        turnover_col = None
        amount_col = None
        for c in raw.columns:
            if "换手" in str(c):
                turnover_col = c
            if "成交" in str(c) and "额" in str(c):
                amount_col = c

        if turnover_col is None:
            logger.warning(f"  ⚠️ ETF {etf_code}: 无换手率列 (cols={raw.columns.tolist()})")
            return None

        df = raw[[date_col, turnover_col]].copy()
        df.columns = ["date", "turnover_pct"]
        if amount_col:
            df["amount"] = pd.to_numeric(raw[amount_col], errors="coerce")
        df["date"] = pd.to_datetime(df["date"])
        df["turnover_pct"] = pd.to_numeric(df["turnover_pct"], errors="coerce")
        df = df.dropna(subset=["turnover_pct"]).sort_values("date").reset_index(drop=True)

        if len(df) < 200:
            logger.warning(f"  ⚠️ ETF {etf_code}: 仅 {len(df)} 条，跳过")
            return None

        try:
            df.to_parquet(cache, index=False)
        except Exception:
            pass

        logger.info(f"  ✅ ETF {etf_code}: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}, {len(df)}条")
        return df

    except Exception as e:
        logger.warning(f"  ⚠️ ETF换手率 {etf_code} 拉取失败: {str(e)[:80]}（降级）")
        return None
