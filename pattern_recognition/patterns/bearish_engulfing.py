"""
Bearish Engulfing（看跌吞没）检测  🟡 第二梯队

实战条件：
  - 单独使用信号弱；必须在顶部形态区域内触发才有效
  - 需配合前置上涨趋势和高位区域（RSI 高位或近期高点附近）

形态特征：
  - 前置：明确上涨趋势，当前处于高位
  - 第一根：阳线（收盘 > 开盘）
  - 第二根：阴线，开盘 >= 第一根收盘，收盘 <= 第一根开盘（完全吞没）
  - 第二根实体越大越强
  - 第二根成交量 > 第一根成交量（放量确认）
  - 出现在近期高点附近（距近期最高价 < 5%）
"""

import logging 

import numpy as np 
import pandas as pd 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_SCAN_BARS =10 # 扫描最近N根K线
_PRE_UPTREND_BARS =20 
_PRE_UPTREND_PCT =0.10 
_HIGH_ZONE_BARS =30 # 近期高点检测窗口
_HIGH_ZONE_TOL =0.05 # 距近期高点容差（5%）
_MIN_ENGULF_RATIO =1.0 # 阴线实体至少完全覆盖阳线实体
_VOL_CONFIRM =True # 是否要求放量确认


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Bearish Engulfing 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表（每个信号一条记录）。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_PRE_UPTREND_BARS +2 :
        return results 

    opens =df ["open"].values 
    closes =df ["close"].values 
    volumes =df ["volume"].values 
    start =max (1 ,n -_SCAN_BARS )

    for i in range (start ,n ):
    # 第一根：阳线
        if closes [i -1 ]<=opens [i -1 ]:
            continue 
        body1_top =closes [i -1 ]
        body1_bottom =opens [i -1 ]
        body1_size =body1_top -body1_bottom 

        # 第二根：阴线
        if closes [i ]>=opens [i ]:
            continue 
        body2_top =opens [i ]
        body2_bottom =closes [i ]
        body2_size =body2_top -body2_bottom 

        # 吞没条件：阴线完全覆盖阳线实体
        if body2_top <body1_top or body2_bottom >body1_bottom :
            continue 

            # 实体大小比例
        if body1_size >0 and body2_size /body1_size <_MIN_ENGULF_RATIO :
            continue 

            # 前置上涨趋势
        pre_start =max (0 ,i -_PRE_UPTREND_BARS )
        pre_pct =(closes [i -1 ]-closes [pre_start ])/closes [pre_start ]
        if pre_pct <_PRE_UPTREND_PCT :
            continue 

            # 高位区域：当前价格接近近期高点
        high_zone_start =max (0 ,i -_HIGH_ZONE_BARS )
        recent_high =df ["high"].values [high_zone_start :i +1 ].max ()
        dist_from_high =(recent_high -closes [i -1 ])/recent_high 
        if dist_from_high >_HIGH_ZONE_TOL :
            continue # 不在高位区域，信号无效

            # 成交量放大确认
        vol_confirm =volumes [i ]>volumes [i -1 ]

        if _VOL_CONFIRM and not vol_confirm :
            continue 

        confidence =_calc_confidence (
        pre_pct ,body2_size /max (body1_size ,1e-9 ),
        dist_from_high ,vol_confirm ,
        )
        results .append (PatternResult (
        pattern_type =PatternType .BEARISH_ENGULFING ,
        start_idx =max (0 ,i -_PRE_UPTREND_BARS ),
        end_idx =i ,
        breakout_idx =i ,# 吞没K线当日即为信号触发点
        confidence =confidence ,
        notes =(
        f"prior advance {pre_pct :.1%}, distance from high {dist_from_high :.1%}, "
        f"engulf ratio {body2_size /max (body1_size ,1e-9 ):.1f}x, "
        f"{'volume up [y]'if vol_confirm else 'volume not up'}"
        ),
        ))

    return results 


def _calc_confidence (
pre_pct :float ,engulf_ratio :float ,
dist_from_high :float ,vol_confirm :bool ,
)->float :
    score =0.0 
    score +=min (pre_pct /0.25 ,1.0 )*0.20 
    score +=min (engulf_ratio /2.0 ,1.0 )*0.25 # 吞没越彻底越好
    score +=(1 -dist_from_high /0.05 )*0.30 # 越接近高点越好
    score +=0.25 if vol_confirm else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
