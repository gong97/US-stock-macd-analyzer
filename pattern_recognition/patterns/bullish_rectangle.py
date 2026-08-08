"""
Bullish Rectangle（看涨矩形 / 箱体上破）检测

形态特征：
  - 上涨后进入箱体震荡
  - 高点和低点都在水平区间内（允许 2% 误差）
  - 持续 15–50 根K线
  - 至少触碰上下轨各 2 次
  - 突破箱顶继续上涨
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_BARS =15 
_MAX_BARS =50 
_BOX_TOL =0.02 # 箱体边界容差（2%）
_MIN_TOUCHES =2 # 上下轨各至少触碰次数
_BREAKOUT_CONFIRM =3 # 突破确认K线数
_PRE_UPTREND_PCT =0.10 # 前置上涨幅度


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Bullish Rectangle 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_MIN_BARS +10 :
        return results 

    closes =df ["close"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    start =max (0 ,n -lookback )

    order =3 
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    trough_idxs =argrelextrema (lows ,np .less ,order =order )[0 ]
    peak_idxs =peak_idxs [peak_idxs >=start ]
    trough_idxs =trough_idxs [trough_idxs >=start ]

    if len (peak_idxs )<_MIN_TOUCHES or len (trough_idxs )<_MIN_TOUCHES :
        return results 

        # 尝试最近的高点组合作为箱顶
    for end_i in range (len (peak_idxs )-1 ,0 ,-1 ):
        seg_peaks =peak_idxs [max (0 ,end_i -4 ):end_i +1 ]
        if len (seg_peaks )<_MIN_TOUCHES :
            continue 

        resistance =highs [seg_peaks ].mean ()
        # 所有高点在阻力线附近
        if highs [seg_peaks ].max ()>resistance *(1 +_BOX_TOL ):
            continue 
        if highs [seg_peaks ].min ()<resistance *(1 -_BOX_TOL ):
            continue 

        pattern_start =int (seg_peaks [0 ])
        pattern_end =int (seg_peaks [-1 ])
        bar_count =pattern_end -pattern_start 
        if bar_count <_MIN_BARS or bar_count >_MAX_BARS :
            continue 

            # 在形态范围内找支撑线
        seg_troughs =trough_idxs [
        (trough_idxs >=pattern_start )&(trough_idxs <=pattern_end )
        ]
        if len (seg_troughs )<_MIN_TOUCHES :
            continue 

        support =lows [seg_troughs ].mean ()
        if lows [seg_troughs ].max ()>support *(1 +_BOX_TOL ):
            continue 
        if lows [seg_troughs ].min ()<support *(1 -_BOX_TOL ):
            continue 

            # 箱体高度合理（不能太窄）
        box_height_pct =(resistance -support )/support 
        if box_height_pct <0.03 :
            continue 

            # 前置上涨趋势
        pre_start =max (0 ,pattern_start -20 )
        pre_pct =(closes [pattern_start ]-closes [pre_start ])/closes [pre_start ]
        if pre_pct <_PRE_UPTREND_PCT :
            continue 

            # 突破箱顶
        breakout_idx =None 
        for k in range (pattern_end +1 ,min (n ,pattern_end +_BREAKOUT_CONFIRM +1 )):
            if closes [k ]>resistance *(1 +_BOX_TOL ):
                breakout_idx =k 
                break 

        confidence =_calc_confidence (pre_pct ,box_height_pct ,len (seg_peaks ),
        len (seg_troughs ),breakout_idx )
        results .append (PatternResult (
        pattern_type =PatternType .BULLISH_RECTANGLE ,
        start_idx =pattern_start ,
        end_idx =pattern_end ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =f"box top {resistance :.2f}, box floor {support :.2f}, height {box_height_pct :.1%}",
        ))
        break 

    return results 


def _calc_confidence (pre_pct :float ,box_height :float ,n_peaks :int ,
n_troughs :int ,breakout_idx :int |None )->float :
    score =0.0 
    score +=min (pre_pct /0.25 ,1.0 )*0.25 
    score +=min (n_peaks /4 ,1.0 )*0.20 
    score +=min (n_troughs /4 ,1.0 )*0.20 
    score +=min (box_height /0.10 ,1.0 )*0.15 
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (score ,1.0 ),2 )
