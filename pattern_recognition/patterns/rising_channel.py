"""
Rising Channel Continuation（上升通道延续）检测

形态特征：
  - 用线性回归拟合高点和低点，形成两条平行上升通道线
  - 通道斜率为正
  - 当前价格回踩下轨（距下轨 < 3%）后出现反弹迹象
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 
from scipy .stats import linregress 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_BARS =20 
_MAX_BARS =80 
_MIN_PEAKS =2 
_MIN_TROUGHS =2 
_CHANNEL_TOL =0.03 # 通道宽度容差（3%）
_LOWER_TOUCH_TOL =0.03 # 回踩下轨容差（3%）
_PARALLEL_TOL =0.30 # 斜率平行容差（两斜率差异 < 30%）


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Rising Channel Continuation 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_MIN_BARS +5 :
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

    if len (peak_idxs )<_MIN_PEAKS or len (trough_idxs )<_MIN_TROUGHS :
        return results 

        # 取最近一段高点和低点拟合通道
    seg_peaks =peak_idxs [-min (len (peak_idxs ),5 ):]
    seg_troughs =trough_idxs [-min (len (trough_idxs ),5 ):]

    pattern_start =int (min (seg_peaks [0 ],seg_troughs [0 ]))
    pattern_end =int (max (seg_peaks [-1 ],seg_troughs [-1 ]))
    bar_count =pattern_end -pattern_start 

    if bar_count <_MIN_BARS or bar_count >_MAX_BARS :
        return results 

        # 拟合上轨（高点）
    x_peaks =(seg_peaks -pattern_start ).astype (float )
    slope_h ,intercept_h ,r_h ,*_ =linregress (x_peaks ,highs [seg_peaks ])

    # 拟合下轨（低点）
    x_troughs =(seg_troughs -pattern_start ).astype (float )
    slope_l ,intercept_l ,r_l ,*_ =linregress (x_troughs ,lows [seg_troughs ])

    # 通道斜率必须为正
    if slope_h <=0 or slope_l <=0 :
        return results 

        # 两条线近似平行
    if slope_h ==0 :
        return results 
    slope_diff =abs (slope_h -slope_l )/abs (slope_h )
    if slope_diff >_PARALLEL_TOL :
        return results 

        # 拟合质量
    if abs (r_h )<0.70 or abs (r_l )<0.70 :
        return results 

        # 当前价格是否在回踩下轨
    current_x =float (n -1 -pattern_start )
    lower_channel_now =intercept_l +slope_l *current_x 
    current_close =closes [-1 ]
    distance_to_lower =(current_close -lower_channel_now )/lower_channel_now 

    touching_lower =distance_to_lower <=_LOWER_TOUCH_TOL 

    # 反弹迹象：最近2根K线收盘价上升
    rebounding =len (closes )>=2 and closes [-1 ]>closes [-2 ]

    breakout_idx =None 
    if touching_lower and rebounding :
        breakout_idx =n -1 # 当前K线即为回踩反弹点

    confidence =_calc_confidence (abs (r_h ),abs (r_l ),slope_diff ,
    distance_to_lower ,breakout_idx )
    results .append (PatternResult (
    pattern_type =PatternType .RISING_CHANNEL ,
    start_idx =pattern_start ,
    end_idx =pattern_end ,
    breakout_idx =breakout_idx ,
    confidence =confidence ,
    notes =f"channel slope {slope_l :.3f}, distance to lower rail {distance_to_lower :.1%}",
    ))
    return results 


def _calc_confidence (r_h :float ,r_l :float ,slope_diff :float ,
dist_lower :float ,breakout_idx :int |None )->float :
    score =0.0 
    score +=((r_h +r_l )/2 )*0.30 
    score +=(1 -slope_diff )*0.20 
    score +=max (0 ,1 -dist_lower /_LOWER_TOUCH_TOL )*0.30 
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
