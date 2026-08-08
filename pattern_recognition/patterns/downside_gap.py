"""
Downside Continuation Gap（下跌持续缺口）检测

形态特征：
  - 在下跌趋势中，今日开盘价 < 昨日最低价（跳空低开）
  - 缺口未被回补（当日最高价 < 昨日最低价）
  - 前置有明确下跌趋势
  - 检测最近 N 根K线内是否存在此形态
"""

import logging 

import pandas as pd 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_SCAN_BARS =5 
_PRE_DOWNTREND_BARS =20 
_PRE_DOWNTREND_PCT =0.10 
_MIN_GAP_PCT =0.005 # 最小缺口大小（0.5%）


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Downside Continuation Gap 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表（每个缺口一条记录）。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_PRE_DOWNTREND_BARS +2 :
        return results 

    opens =df ["open"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    closes =df ["close"].values 
    start =max (1 ,n -_SCAN_BARS )

    for i in range (start ,n ):
        prev_low =lows [i -1 ]
        curr_open =opens [i ]
        curr_high =highs [i ]

        # 跳空低开
        gap_size =prev_low -curr_open 
        if gap_size <=0 :
            continue 

        gap_pct =gap_size /prev_low 
        if gap_pct <_MIN_GAP_PCT :
            continue 

            # 缺口未回补（当日最高 < 昨日最低）
        if curr_high >=prev_low :
            continue 

            # 前置下跌趋势
        pre_start =max (0 ,i -_PRE_DOWNTREND_BARS )
        pre_pct =(closes [pre_start ]-closes [i -1 ])/closes [pre_start ]
        if pre_pct <_PRE_DOWNTREND_PCT :
            continue 

        confidence =_calc_confidence (gap_pct ,pre_pct )
        results .append (PatternResult (
        pattern_type =PatternType .DOWNSIDE_GAP ,
        start_idx =max (0 ,i -_PRE_DOWNTREND_BARS ),
        end_idx =i ,
        breakout_idx =i ,# 缺口当日即为突破点
        confidence =confidence ,
        notes =f"gap {gap_pct :.1%}, prior decline {pre_pct :.1%}",
        ))

    return results 


def _calc_confidence (gap_pct :float ,pre_pct :float )->float :
    score =0.0 
    score +=min (gap_pct /0.03 ,1.0 )*0.40 
    score +=min (pre_pct /0.30 ,1.0 )*0.40 
    score +=0.20 
    return round (min (score ,1.0 ),2 )
