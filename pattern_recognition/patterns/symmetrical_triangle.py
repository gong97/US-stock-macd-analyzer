"""
Symmetrical Triangle Up Breakout（对称三角向上突破）检测

形态特征：
  - 前置有上涨趋势
  - 高点逐步降低，低点逐步抬高，形成收敛三角
  - 最终顺原上涨趋势方向向上突破
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 
from scipy .stats import linregress 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_BARS =15 
_MAX_BARS =60 
_MIN_PEAKS =2 
_MIN_TROUGHS =2 
_CONVERGENCE_MIN =0.30 # 末端宽度至少收敛到起始宽度的30%以下


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Symmetrical Triangle Up Breakout 形态。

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

    if len (peak_idxs )<_MIN_PEAKS or len (trough_idxs )<_MIN_TROUGHS :
        return results 

    for end_i in range (len (peak_idxs )-1 ,0 ,-1 ):
        seg_peaks =peak_idxs [max (0 ,end_i -3 ):end_i +1 ]
        if len (seg_peaks )<_MIN_PEAKS :
            continue 

        pattern_start =int (seg_peaks [0 ])
        pattern_end =int (seg_peaks [-1 ])
        bar_count =pattern_end -pattern_start 
        if bar_count <_MIN_BARS or bar_count >_MAX_BARS :
            continue 

            # 高点下降
        x_peaks =np .arange (len (seg_peaks ))
        slope_h ,intercept_h ,*_ =linregress (x_peaks ,highs [seg_peaks ])
        if slope_h >=0 :
            continue 

            # 低点上升
        seg_troughs =trough_idxs [
        (trough_idxs >=pattern_start )&(trough_idxs <=pattern_end )
        ]
        if len (seg_troughs )<_MIN_TROUGHS :
            continue 

        x_troughs =np .arange (len (seg_troughs ))
        slope_l ,intercept_l ,*_ =linregress (x_troughs ,lows [seg_troughs ])
        if slope_l <=0 :
            continue 

            # 收敛验证
        width_start =highs [seg_peaks [0 ]]-lows [seg_troughs [0 ]]
        width_end =(
        (intercept_h +slope_h *x_peaks [-1 ])
        -(intercept_l +slope_l *x_troughs [-1 ])
        )
        if width_end <=0 or width_end /width_start >_CONVERGENCE_MIN :
            continue 

            # 前置上涨趋势（形态起点前20根K线涨幅>=10%）
        pre_start =max (0 ,pattern_start -20 )
        pre_pct =(closes [pattern_start ]-closes [pre_start ])/closes [pre_start ]
        if pre_pct <0.10 :
            continue 

            # 向上突破
        upper_at_end =intercept_h +slope_h *x_peaks [-1 ]
        breakout_idx =None 
        for k in range (pattern_end +1 ,min (n ,pattern_end +6 )):
            if closes [k ]>upper_at_end :
                breakout_idx =k 
                break 

        confidence =_calc_confidence (pre_pct ,width_end /width_start ,
        bar_count ,breakout_idx )
        results .append (PatternResult (
        pattern_type =PatternType .SYMMETRICAL_TRIANGLE_UP ,
        start_idx =pattern_start ,
        end_idx =pattern_end ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =f"prior advance {pre_pct :.1%}, convergence {width_end /width_start :.1%}",
        ))
        break 

    return results 


def _calc_confidence (pre_pct :float ,convergence_ratio :float ,
bar_count :int ,breakout_idx :int |None )->float :
    score =0.0 
    score +=min (pre_pct /0.30 ,1.0 )*0.30 
    score +=(1 -convergence_ratio )*0.25 
    score +=(1 -abs (bar_count -35 )/35 )*0.25 
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
