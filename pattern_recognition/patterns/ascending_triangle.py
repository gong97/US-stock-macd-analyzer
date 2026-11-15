"""
Ascending Triangle（上升三角形）检测

形态特征：
  - 上方有水平阻力线（近期高点在同一水平，允许 1% 误差）
  - 低点逐步抬高（至少 3 个上升低点）
  - 持续 20–60 根K线
  - 向上突破阻力线，偏多方向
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
_RESISTANCE_TOL =0.01 # 阻力线水平容差（1%）
_MIN_HIGHS =2 # 至少2个触及阻力线的高点
_MIN_RISING_LOWS =3 # 至少3个上升低点
_BREAKOUT_CONFIRM =3 # 突破后确认K线数


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Ascending Triangle 形态。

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

    # 找局部高点和低点
    order =3 
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    trough_idxs =argrelextrema (lows ,np .less ,order =order )[0 ]

    peak_idxs =peak_idxs [peak_idxs >=start ]
    trough_idxs =trough_idxs [trough_idxs >=start ]

    if len (peak_idxs )<_MIN_HIGHS or len (trough_idxs )<_MIN_RISING_LOWS :
        return results 

        # 尝试不同的形态起止范围
    for end_i in range (len (peak_idxs )-1 ,0 ,-1 ):
        for start_i in range (max (0 ,end_i -5 ),end_i ):
            seg_peaks =peak_idxs [start_i :end_i +1 ]
            if len (seg_peaks )<_MIN_HIGHS :
                continue 

            pattern_start =int (seg_peaks [0 ])
            pattern_end =int (seg_peaks [-1 ])
            bar_count =pattern_end -pattern_start 
            if bar_count <_MIN_BARS or bar_count >_MAX_BARS :
                continue 

                # 阻力线：所有高点在同一水平
            resistance =highs [seg_peaks ].mean ()
            if highs [seg_peaks ].max ()>resistance *(1 +_RESISTANCE_TOL ):
                continue 
            if highs [seg_peaks ].min ()<resistance *(1 -_RESISTANCE_TOL ):
                continue 

                # 上升低点：在形态范围内的低点逐步抬高
            seg_troughs =trough_idxs [
            (trough_idxs >=pattern_start )&(trough_idxs <=pattern_end )
            ]
            if len (seg_troughs )<_MIN_RISING_LOWS :
                continue 

            trough_prices =lows [seg_troughs ]
            if not _is_rising (trough_prices ):
                continue 

                # 突破检测
            breakout_idx =None 
            for k in range (pattern_end +1 ,min (n ,pattern_end +_BREAKOUT_CONFIRM +1 )):
                if closes [k ]>resistance *(1 +_RESISTANCE_TOL ):
                    breakout_idx =k 
                    break 

            confidence =_calc_confidence (len (seg_peaks ),len (seg_troughs ),
            bar_count ,breakout_idx )
            results .append (PatternResult (
            pattern_type =PatternType .ASCENDING_TRIANGLE ,
            start_idx =pattern_start ,
            end_idx =pattern_end ,
            breakout_idx =breakout_idx ,
            confidence =confidence ,
            notes =f"resistance {resistance :.2f}, {len (seg_troughs )} rising lows",
            ))
            break 
        if results :
            break 

    return results 


def _is_rising (values :np .ndarray )->bool :
    """检查序列是否整体呈上升趋势（后值 >= 前值，允许一次例外）。"""
    if len (values )<2 :
        return False 
    drops =sum (1 for i in range (1 ,len (values ))if values [i ]<values [i -1 ])
    return drops <=1 


def _calc_confidence (n_peaks :int ,n_troughs :int ,
bar_count :int ,breakout_idx :int |None )->float :
    score =0.0 
    score +=min (n_peaks /4 ,1.0 )*0.25 
    score +=min (n_troughs /5 ,1.0 )*0.25 
    score +=(1 -abs (bar_count -40 )/40 )*0.30 
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
