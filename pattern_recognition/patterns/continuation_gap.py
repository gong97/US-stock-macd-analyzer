"""
Continuation Gap / Runaway Gap（持续缺口 / 中继缺口）检测

形态特征：
  - 在上涨趋势中，今日开盘价 > 昨日最高价（跳空高开）
  - 缺口未被回补（当日最低价 > 昨日最高价）
  - 前置有明确上涨趋势
  - 检测最近 N 根K线内是否存在此形态
"""

import logging 

import pandas as pd 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_SCAN_BARS =5 # 扫描最近N根K线
_PRE_UPTREND_BARS =20 # 前置上涨趋势检测窗口
_PRE_UPTREND_PCT =0.10 # 前置上涨幅度阈值
_MIN_GAP_PCT =0.005 # 最小缺口大小（0.5%）


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Continuation Gap 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表（每个缺口一条记录）。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_PRE_UPTREND_BARS +2 :
        return results 

    opens =df ["open"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    closes =df ["close"].values 
    start =max (1 ,n -_SCAN_BARS )

    for i in range (start ,n ):
        prev_high =highs [i -1 ]
        curr_open =opens [i ]
        curr_low =lows [i ]
        curr_close =closes [i ]

        # 跳空高开
        gap_size =curr_open -prev_high 
        if gap_size <=0 :
            continue 

        gap_pct =gap_size /prev_high 
        if gap_pct <_MIN_GAP_PCT :
            continue 

            # 缺口未回补（当日最低 > 昨日最高）
        if curr_low <=prev_high :
            continue 

            # 前置上涨趋势
        pre_start =max (0 ,i -_PRE_UPTREND_BARS )
        pre_pct =(closes [i -1 ]-closes [pre_start ])/closes [pre_start ]
        if pre_pct <_PRE_UPTREND_PCT :
            continue 

        confidence =_calc_confidence (gap_pct ,pre_pct )
        results .append (PatternResult (
        pattern_type =PatternType .CONTINUATION_GAP ,
        start_idx =max (0 ,i -_PRE_UPTREND_BARS ),
        end_idx =i ,
        breakout_idx =i ,# 缺口当日即为突破点
        confidence =confidence ,
        notes =f"gap {gap_pct :.1%}, prior advance {pre_pct :.1%}",
        ))

    return results 


def _calc_confidence (gap_pct :float ,pre_pct :float )->float :
    score =0.0 
    score +=min (gap_pct /0.03 ,1.0 )*0.40 # 缺口越大越强
    score +=min (pre_pct /0.30 ,1.0 )*0.40 # 前置趋势越强越好
    score +=0.20 # 缺口未回补本身加分
    return round (min (score ,1.0 ),2 )
