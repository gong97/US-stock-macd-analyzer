"""
Descending Triangle（下降三角形）检测

形态特征：
  - 下方有水平支撑线（近期低点在同一水平，允许 1% 误差）
  - 高点逐步降低（至少 3 个下降高点）
  - 持续 20–60 根K线
  - 跌破支撑线，偏空方向
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_BARS =20 
_MAX_BARS =60 
_SUPPORT_TOL =0.01 # 支撑线水平容差（1%）
_MIN_LOWS =2 # 至少2个触及支撑线的低点
_MIN_FALLING_HIGHS =3 # 至少3个下降高点
_BREAKOUT_CONFIRM =3 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Descending Triangle 形态。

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

    if len (trough_idxs )<_MIN_LOWS or len (peak_idxs )<_MIN_FALLING_HIGHS :
        return results 

        # 尝试不同的低点组合作为支撑线
    for end_i in range (len (trough_idxs )-1 ,0 ,-1 ):
        for start_i in range (max (0 ,end_i -5 ),end_i ):
            seg_troughs =trough_idxs [start_i :end_i +1 ]
            if len (seg_troughs )<_MIN_LOWS :
                continue 

            pattern_start =int (seg_troughs [0 ])
            pattern_end =int (seg_troughs [-1 ])
            bar_count =pattern_end -pattern_start 
            if bar_count <_MIN_BARS or bar_count >_MAX_BARS :
                continue 

                # 支撑线：所有低点在同一水平
            support =lows [seg_troughs ].mean ()
            if lows [seg_troughs ].max ()>support *(1 +_SUPPORT_TOL ):
                continue 
            if lows [seg_troughs ].min ()<support *(1 -_SUPPORT_TOL ):
                continue 

                # 下降高点：在形态范围内的高点逐步降低
            seg_peaks =peak_idxs [
            (peak_idxs >=pattern_start )&(peak_idxs <=pattern_end )
            ]
            if len (seg_peaks )<_MIN_FALLING_HIGHS :
                continue 

            peak_prices =highs [seg_peaks ]
            if not _is_falling (peak_prices ):
                continue 

                # 前置下跌趋势
            pre_start =max (0 ,pattern_start -20 )
            pre_pct =(closes [pre_start ]-closes [pattern_start ])/closes [pre_start ]
            if pre_pct <0.08 :
                continue 

                # 跌破支撑线
            breakout_idx =None 
            for k in range (pattern_end +1 ,min (n ,pattern_end +_BREAKOUT_CONFIRM +1 )):
                if closes [k ]<support *(1 -_SUPPORT_TOL ):
                    breakout_idx =k 
                    break 

            confidence =_calc_confidence (len (seg_peaks ),len (seg_troughs ),
            bar_count ,breakout_idx )
            results .append (PatternResult (
            pattern_type =PatternType .DESCENDING_TRIANGLE ,
            start_idx =pattern_start ,
            end_idx =pattern_end ,
            breakout_idx =breakout_idx ,
            confidence =confidence ,
            notes =f"support {support :.2f}, {len (seg_peaks )} descending highs",
            ))
            break 
        if results :
            break 

    return results 


def _is_falling (values :np .ndarray )->bool :
    """检查序列是否整体呈下降趋势（后值 <= 前值，允许一次例外）。"""
    if len (values )<2 :
        return False 
    rises =sum (1 for i in range (1 ,len (values ))if values [i ]>values [i -1 ])
    return rises <=1 


def _calc_confidence (n_peaks :int ,n_troughs :int ,
bar_count :int ,breakout_idx :int |None )->float :
    score =0.0 
    score +=min (n_peaks /4 ,1.0 )*0.25 
    score +=min (n_troughs /4 ,1.0 )*0.25 
    score +=(1 -abs (bar_count -40 )/40 )*0.30 
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
