"""
板块分类配置字典 & 自适应估值引擎
================================
根据不同板块类型，动态调整温度计算的因子权重。

数据源分层：
  L1: 乐咕乐股 PE/PB 月频长历史（仅宽基可用，乐咕正常时）
  L2: 中证官网 PE + 股息率 日线20条（所有中证指数）
  L3: 东财行业日线（价格+换手率，限流过了就用）
  L4: 历史行情 → ERP 公式 = 1/PE - 10Y国债
  fallback: 价格波动温度（ATR百分位）

用法：
  from config import SECTOR_REGISTRY, get_sector_config
  from sector_engine import SectorValuationEngine
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ============================================================
# 1. 板块类型配置字典
# ============================================================
# ============================================================
# 旧版兼容: fetcher.py / calculator.py 用的常量
# ============================================================

PE_COL = "滚动市盈率"
PB_COL = "滚动市净率"
DATE_COL = "日期"
TEMPERATURE_HIGH = 70   # 止盈阈值
TEMPERATURE_LOW = 30    # 定投阈值
MIN_HISTORY_YEARS = 3
DEFAULT_HISTORY_YEARS = 15
INDICES = ["沪深300", "中证500", "中证1000", "上证50", "创业板指", "科创50"]
INDEX_LABELS = {
    "沪深300": {"symbol": "000300", "label": "沪深300", "desc": "大盘股核心"},
    "中证500": {"symbol": "000905", "label": "中证500", "desc": "中盘成长"},
    "中证1000": {"symbol": "000852", "label": "中证1000", "desc": "小盘股"},
    "上证50": {"symbol": "000016", "label": "上证50", "desc": "大盘蓝筹"},
    "创业板指": {"symbol": "399006", "label": "创业板指", "desc": "科技成长"},
    "科创50": {"symbol": "000688", "label": "科创50", "desc": "硬科技"},
}
INDEX_CFG = {
    "000300": {"label": "沪深300"},
    "000905": {"label": "中证500"},
    "000852": {"label": "中证1000"},
    "000016": {"label": "上证50"},
    "399006": {"label": "创业板指"},
    "000688": {"label": "科创50"},
}


@dataclass
class FactorWeight:
    """单个因子的权重配置"""
    name: str              # 因子名: pe / pb / ps / erp / dividend_yield / roe / turnover
    weight: float          # 权重（加总应为 1.0）
    source: str            # 首选数据源: "legulegu" / "csindex" / "eastmoney" / "derived"
    fallback_source: str   # 降级数据源


@dataclass
class SectorConfig:
    """板块分类配置"""
    category: str                     # broad / finance_cycle / consumer / growth / cycle
    description: str                  # 描述
    factors: List[FactorWeight]       # 因子及权重
    min_history_years: float = 5.0    # 历史不足则打标签
    negative_handle: str = "null"     # 负值处理: null / abs / cap_zero

    def weight_sum(self) -> float:
        return sum(f.weight for f in self.factors)

    def get_active_factors(self) -> Dict[str, float]:
        """返回 {因子名: 权重} 字典"""
        return {f.name: f.weight for f in self.factors}


# ============================================================
# 2. 代码 ↔ 中文名 映射（乐咕用中文名，中证用代码）
# ============================================================

# 乐咕乐股支持的中文名列表（已验证）
# 来源: stock_index_pe_lg / stock_index_pb_lg 的 symbol 参数
LEGULEGU_CN = {
    "沪深300", "中证500", "中证1000", "上证50", "上证180",
    "深证成指", "创业板指", "科创50", "北证50", "上证指数",
    "深证综指", "中证100", "中证200", "中证800", "中证全指",
    "中证红利", "红利指数", "中证消费", "中证医药",
    "中证银行", "中证煤炭", "中证全指证券公司", "中证有色",
}

# 代码 → 中文名（乐咕用中文名时做转换）
CODE_TO_CN: Dict[str, str] = {
    # 宽基
    "000300": "沪深300", "000905": "中证500", "000852": "中证1000",
    "000016": "上证50", "000010": "上证180", "000001": "上证指数",
    "399001": "深证成指", "399006": "创业板指", "000688": "科创50",
    "899050": "北证50",
    # 金融周期
    "000947": "中证银行", "000950": "中证煤炭",
    "000948": "中证全指证券公司", "000819": "中证有色",
    "H30184": "中证红利", "000922": "中证红利",
    # 消费医药
    "000945": "中证消费", "000933": "中证医药",
    "931068": "中证白酒",
    # 科技成长
    "H30353": "中证新能源",
}


def to_legulegu_symbol(code: str) -> str:
    """转成乐咕乐股能识别的中文名"""
    code = str(code).strip()
    # 如果直接是中文名，查 LEGULEGU_CN
    if code in LEGULEGU_CN:
        return code
    # 查 CODE_TO_CN
    cn = CODE_TO_CN.get(code, code)
    return cn if cn in LEGULEGU_CN else code


def to_csindex_code(code: str) -> str:
    """转成中证官网格式（纯数字6位，H/C 开头保留）"""
    code = str(code).strip()
    # 如果已经是 H 或 9/0 开头，直接返回
    if code.startswith("H") or len(code) > 6:
        return code
    return code.zfill(6)


# ============================================================
# 3. 板块注册表（指数代码 → 配置映射）
# ============================================================

# --- 预设配置 ---
BROAD = SectorConfig(
    category="broad",
    description="宽基指数（沪深300/中证500/中证1000等）",
    factors=[
        FactorWeight("pe", 0.40, "legulegu", "csindex"),
        FactorWeight("pb", 0.40, "legulegu", "derived"),
        FactorWeight("erp", 0.20, "derived", "derived"),
    ],
)

FINANCE_CYCLE = SectorConfig(
    category="finance_cycle",
    description="金融周期（银行/煤炭/红利/券商/有色）",
    factors=[
        FactorWeight("pb", 0.60, "legulegu", "derived"),
        FactorWeight("pe", 0.20, "legulegu", "csindex"),
        FactorWeight("dividend_yield", 0.20, "csindex", "derived"),
    ],
)

CONSUMER = SectorConfig(
    category="consumer",
    description="大消费医药（消费/医药/白酒/食品）",
    factors=[
        FactorWeight("pe", 0.50, "csindex", "legulegu"),
        FactorWeight("pb", 0.30, "legulegu", "derived"),
        FactorWeight("roe", 0.20, "derived", "derived"),
    ],
)

GROWTH = SectorConfig(
    category="growth",
    description="科技成长（半导体/新能源/光伏/军工）",
    factors=[
        FactorWeight("ps", 0.50, "derived", "derived"),
        FactorWeight("crowding", 0.50, "eastmoney", "derived"),
    ],
)

CYCLE = SectorConfig(
    category="cycle",
    description="强周期（钢铁/化工/能源）",
    factors=[
        FactorWeight("pb", 0.45, "legulegu", "derived"),
        FactorWeight("pe", 0.35, "csindex", "legulegu"),
        FactorWeight("dividend_yield", 0.20, "csindex", "derived"),
    ],
)

# --- 指数注册表 ---
# key: 用户输入的 index_code（乐咕/中证通用格式）
SECTOR_REGISTRY: Dict[str, SectorConfig] = {
    # ============ 宽基 ============
    "000300": BROAD, "沪深300": BROAD,
    "000905": BROAD, "中证500": BROAD,
    "000852": BROAD, "中证1000": BROAD,
    "000016": BROAD, "上证50": BROAD,
    "000813": BROAD, "国证半导体": BROAD,

    # ============ 金融周期 ============
    "000947": FINANCE_CYCLE, "中证银行": FINANCE_CYCLE,
    "H30184": FINANCE_CYCLE, "中证红利": FINANCE_CYCLE, "红利指数": FINANCE_CYCLE,
    "000950": FINANCE_CYCLE, "中证煤炭": FINANCE_CYCLE,
    "000948": FINANCE_CYCLE, "中证全指证券公司": FINANCE_CYCLE, "中证券商": FINANCE_CYCLE,
    "000819": FINANCE_CYCLE, "中证有色金属": FINANCE_CYCLE,
    "中证金融": FINANCE_CYCLE, "中证保险": FINANCE_CYCLE,

    # ============ 消费医药 ============
    "000945": CONSUMER, "中证消费": CONSUMER,
    "000933": CONSUMER, "中证医药": CONSUMER,
    "931068": CONSUMER, "中证白酒": CONSUMER,
    "中证食品": CONSUMER, "中证家电": CONSUMER,

    # ============ 科技成长 ============
    "931724": GROWTH, "中证半导体": GROWTH,
    "931865": GROWTH, "中证光伏产业": GROWTH, "中证光伏": GROWTH,
    "H30353": GROWTH, "中证新能源": GROWTH,
    "930713": GROWTH, "中证新能源汽车": GROWTH,
    "中证军工": GROWTH, "中证机器人": GROWTH,

    # ============ 强周期 ============
    "中证钢铁": CYCLE, "中证化工": CYCLE, "中证能源": CYCLE,
}


# ============================================================
# 3. 接口：查配置 + 自动识别
# ============================================================

def get_sector_config(index_code: str) -> SectorConfig:
    """根据指数代码查配置，查不到用宽基兜底"""
    code = str(index_code).strip()
    if code in SECTOR_REGISTRY:
        return SECTOR_REGISTRY[code]
    # 模糊匹配
    for key, cfg in SECTOR_REGISTRY.items():
        if key in code or code in key:
            return cfg
    # 兜底：宽基
    return BROAD


def auto_detect_category(index_code: str) -> str:
    """返回指数所属类别"""
    return get_sector_config(index_code).category


# ============================================================
# 4. 数据源接口配置（因子 → akshare 函数映射）
# ============================================================

@dataclass
class FactorDataSource:
    """因子数据源定义"""
    factor: str                          # 因子名
    akshare_fn: str                      # akshare 函数名
    params_template: Dict[str, str]      # 固定参数模板
    value_col: str                       # 值所在的列
    date_col: str                        # 日期列
    freq: str = "monthly"                # 返回数据频率


FACTOR_SOURCES: Dict[str, List[FactorDataSource]] = {
    # --- PE ---
    "pe": [
        FactorDataSource("pe", "stock_index_pe_lg",
                         {"symbol_param": "symbol", "value": None},  # symbol 动态传
                         value_col="滚动市盈率", date_col="日期", freq="monthly"),
        FactorDataSource("pe", "index_value_csindex",
                         {"symbol_param": "symbol", "value": None},
                         value_col="市盈率1", date_col="日期", freq="daily"),
    ],
    # --- PB ---
    "pb": [
        FactorDataSource("pb", "stock_index_pb_lg",
                         {"symbol_param": "symbol", "value": None},
                         value_col="滚动市净率", date_col="日期", freq="monthly"),
    ],
    # --- 股息率 ---
    "dividend_yield": [
        FactorDataSource("dividend_yield", "index_value_csindex",
                         {"symbol_param": "symbol", "value": None},
                         value_col="股息率1", date_col="日期", freq="daily"),
    ],
    # --- ERP（推导：1/PE - 10Y国债）---
    "erp": [
        FactorDataSource("erp", "_derive_erp_from_pe",
                         {}, value_col="erp", date_col="日期", freq="monthly"),
    ],
    # --- ROE（推导：净利润/净资产 ≈ PE倒数 × (净资产/市值)）---
    "roe": [
        FactorDataSource("roe", "_derive_roe_from_pb_pe",
                         {}, value_col="roe", date_col="日期", freq="monthly"),
    ],
    # --- PS / crowding / turnover ---
    "ps": [FactorDataSource("ps", "_derive_ps", {}, "ps", "日期")],
    "crowding": [FactorDataSource("crowding", "_derive_crowding", {}, "crowding", "日期")],
    "turnover": [FactorDataSource("turnover", "stock_board_industry_hist_em",
                                  {"symbol_param": "symbol", "value": None},
                                  value_col="换手率", date_col="日期", freq="daily")],
}


# ============================================================
# 5. 展示工具
# ============================================================

def print_config_table():
    """打印所有板块类型的权重配置"""
    print("=" * 70)
    print("📐 板块类型 → 因子权重配置")
    print("=" * 70)
    for cat, cfg in [("broad", BROAD), ("finance_cycle", FINANCE_CYCLE),
                     ("consumer", CONSUMER), ("growth", GROWTH), ("cycle", CYCLE)]:
        factors_str = " + ".join(
            f"{f.weight:.0%}·{f.name.upper()}" for f in cfg.factors)
        print(f"  {cat:16s} | {cfg.description:16s} | {factors_str}")
    print("-" * 70)
    print(f"注册表共 {len(SECTOR_REGISTRY)} 个指数条目")
    # 类别计数
    from collections import Counter
    c = Counter(cfg.category for cfg in SECTOR_REGISTRY.values())
    for cat, cnt in c.most_common():
        print(f"  {cat:16s}: {cnt}")


if __name__ == "__main__":
    print_config_table()
    print(f"\n注册表共 {len(SECTOR_REGISTRY)} 个指数条目")
