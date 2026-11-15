"""
Bullish Engulfing（看涨吞没）检测  🟡 第二梯队

实战条件：
  - 底部最强的单一K线信号
  - 需在下跌趋势末端或支撑区域内触发才有效
  - 成交量放大是关键确认条件

形态特征：
  - 前置：明确下跌趋势，当前处于低位
  - 第一根：阴线（收盘 < 开盘）
  - 第二根：阳线，开盘 <= 第一根收盘，收盘 >= 第一根开盘（完全吞没）
  - 第二根实体越大越强
  - 第二根成交量 > 第一根成交量（放量确认）
  - 出现在近期低点附近（距近期最低价 < 5%）
"""

import logging 

import numpy as np 
import pandas as pd 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_SCAN_BARS =10 
_PRE_DOWNTREND_BARS =20 
_PRE_DOWNTREND_PCT =0.10 
_LOW_ZONE_BARS =30 
_LOW_ZONE_TOL =0.05 # 距近期低点容差（5%）
_MIN_ENGULF_RATIO =1.0 
_VOL_CONFIRM =True 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Bullish Engulfing 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_PRE_DOWNTREND_BARS +2 :
        return results 

    opens =df ["open"].values 
    closes =df ["close"].values 
    lows =df ["low"].values 
    volumes =df ["volume"].values 
    start =max (1 ,n -_SCAN_BARS )

    for i in range (start ,n ):
    # 第一根：阴线
        if closes [i -1 ]>=opens [i -1 ]:
            continue 
        body1_top =opens [i -1 ]
        body1_bottom =closes [i -1 ]
        body1_size =body1_top -body1_bottom 

        # 第二根：阳线
        if closes [i ]<=opens [i ]:
            continue 
        body2_top =closes [i ]
        body2_bottom =opens [i ]
        body2_size =body2_top -body2_bottom 

        # 吞没条件：阳线完全覆盖阴线实体
        if body2_top <body1_top or body2_bottom >body1_bottom :
            continue 

        if body1_size >0 and body2_size /body1_size <_MIN_ENGULF_RATIO :
            continue 

            # 前置下跌趋势
        pre_start =max (0 ,i -_PRE_DOWNTREND_BARS )
        pre_pct =(closes [pre_start ]-closes [i -1 ])/closes [pre_start ]
        if pre_pct <_PRE_DOWNTREND_PCT :
            continue 

            # 低位区域：当前价格接近近期低点
        low_zone_start =max (0 ,i -_LOW_ZONE_BARS )
        recent_low =lows [low_zone_start :i +1 ].min ()
        dist_from_low =(closes [i -1 ]-recent_low )/recent_low 
        if dist_from_low >_LOW_ZONE_TOL :
            continue 

            # 成交量放大确认
        vol_confirm =volumes [i ]>volumes [i -1 ]
        if _VOL_CONFIRM and not vol_confirm :
            continue 

        confidence =_calc_confidence (
        pre_pct ,body2_size /max (body1_size ,1e-9 ),
        dist_from_low ,vol_confirm ,
        )
        results .append (PatternResult (
        pattern_type =PatternType .BULLISH_ENGULFING ,
        start_idx =max (0 ,i -_PRE_DOWNTREND_BARS ),
        end_idx =i ,
        breakout_idx =i ,
        confidence =confidence ,
        notes =(
        f"prior decline {pre_pct :.1%}, distance from low {dist_from_low :.1%}, "
        f"engulf ratio {body2_size /max (body1_size ,1e-9 ):.1f}x, "
        f"{'volume up [y]'if vol_confirm else 'volume not up'}"
        ),
        ))

    return results 


def _calc_confidence (
pre_pct :float ,engulf_ratio :float ,
dist_from_low :float ,vol_confirm :bool ,
)->float :
    score =0.0 
    score +=min (pre_pct /0.25 ,1.0 )*0.20 
    score +=min (engulf_ratio /2.0 ,1.0 )*0.25 
    score +=(1 -dist_from_low /0.05 )*0.30 
    score +=0.25 if vol_confirm else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
