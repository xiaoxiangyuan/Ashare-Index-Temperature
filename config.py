"""
A股宽基指数配置
===============
每个指数包含：
  - name_akshare : akshare 乐咕乐股接口用的代码（实测可用）
  - display_name : 展示名称（含替代标注）
  - code_cn      : 中文指数代码（如 000300）
  - is_proxy     : 是否为替代口径
"""

# ---- 核心宽基指数 ----
INDICES = [
    {
        "name_akshare": "沪深300",
        "display_name": "沪深300",
        "code_cn": "000300",
        "is_proxy": False,
        "etf_code": "510300",        # 华泰柏瑞沪深300ETF
        "gxl_akshare": "沪深300",    # 乐咕乐股股息率接口
    },
    {
        "name_akshare": "中证500",
        "display_name": "中证500",
        "code_cn": "000905",
        "is_proxy": False,
        "etf_code": "510500",        # 南方中证500ETF
        "gxl_akshare": "中证500",
    },
    {
        "name_akshare": "中证1000",
        "display_name": "中证1000",
        "code_cn": "000852",
        "is_proxy": False,
        "etf_code": "512100",        # 南方中证1000ETF
        "gxl_akshare": "中证1000",
    },
    {
        "name_akshare": "上证50",
        "display_name": "上证50",
        "code_cn": "000016",
        "is_proxy": False,
        "etf_code": "510050",        # 华夏上证50ETF
        "gxl_akshare": "上证50",
    },
    {
        "name_akshare": "创业板50",
        "display_name": "创业板50(替代创业板指)",
        "code_cn": "399006",
        "is_proxy": True,
        "proxy_note": "乐咕乐股无创业板指原始数据，用创业板50代理",
        "etf_code": "159949",        # 华安创业板50ETF
        "gxl_akshare": "创业板50",
    },
]

# ---- 估值阈值 ----
TEMPERATURE_HIGH = 75   # 高估边界
TEMPERATURE_LOW = 25   # 低估边界

# ---- 历史窗口要求（年） ----
MIN_HISTORY_YEARS = 5   # 样本不足标记阈值
DEFAULT_HISTORY_YEARS = 10  # 优先使用的窗口

# ---- akshare 字段映射（乐咕乐股返回列名） ----
PE_COL = "滚动市盈率"
PB_COL = "市净率"
DATE_COL = "日期"
