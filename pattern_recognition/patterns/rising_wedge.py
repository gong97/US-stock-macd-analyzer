"""
Rising Wedge（上升楔形）检测  🟡 第二梯队

实战条件：
  - Bulkowski: 完成率约 69%，假突破率偏高
  - 必须配合成交量萎缩才有效

形态特征：
  - 前置：上涨趋势
  - 高点和低点都在上升，但低点上升斜率 > 高点上升斜率（楔形收敛）
  - 两条趋势线向上收敛（与上升三角形不同：两线都倾斜）
  - 持续 20–60 根K线
  - 成交量在楔形内逐步萎缩（关键条件）
  - 向下突破楔形下轨（反转信号）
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
_MAX_BARS =60 
_MIN_PEAKS =2 
_MIN_TROUGHS =2 
_VOL_SHRINK_REQUIRED =True # 成交量萎缩是必要条件
_VOL_SHRINK_RATIO =0.80 # 楔形后半段均量 < 前半段均量 × 80%
_CONVERGENCE_MIN =0.20 # 末端宽度至少收敛到起始宽度的20%以下
_PRE_UPTREND_PCT =0.10 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Rising Wedge 形态。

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
    volumes =df ["volume"].values 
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

            # 高点上升（正斜率）
        x_peaks =np .arange (len (seg_peaks ),dtype =float )
        slope_h ,intercept_h ,*_ =linregress (x_peaks ,highs [seg_peaks ])
        if slope_h <=0 :
            continue 

            # 低点也上升（正斜率）
        seg_troughs =trough_idxs [
        (trough_idxs >=pattern_start )&(trough_idxs <=pattern_end )
        ]
        if len (seg_troughs )<_MIN_TROUGHS :
            continue 

        x_troughs =np .arange (len (seg_troughs ),dtype =float )
        slope_l ,intercept_l ,*_ =linregress (x_troughs ,lows [seg_troughs ])
        if slope_l <=0 :
            continue 

            # 楔形条件：低点斜率 > 高点斜率（收敛向上）
            # 用归一化斜率比较（除以各自起始价格）
        norm_slope_h =slope_h /highs [seg_peaks [0 ]]
        norm_slope_l =slope_l /lows [seg_troughs [0 ]]
        if norm_slope_l <=norm_slope_h :
            continue # 不收敛，不是楔形

            # 收敛验证
        width_start =highs [seg_peaks [0 ]]-lows [seg_troughs [0 ]]
        width_end =(
        (intercept_h +slope_h *x_peaks [-1 ])
        -(intercept_l +slope_l *x_troughs [-1 ])
        )
        if width_end <=0 or width_end /width_start >(1 -_CONVERGENCE_MIN ):
            continue 

            # 成交量萎缩（关键条件）
        mid =(pattern_start +pattern_end )//2 
        vol_first_half =volumes [pattern_start :mid ].mean ()
        vol_second_half =volumes [mid :pattern_end +1 ].mean ()
        vol_shrink =vol_second_half <vol_first_half *_VOL_SHRINK_RATIO 

        if _VOL_SHRINK_REQUIRED and not vol_shrink :
            continue # 无量缩，信号无效

            # 前置上涨趋势
        pre_start =max (0 ,pattern_start -20 )
        pre_pct =(closes [pattern_start ]-closes [pre_start ])/closes [pre_start ]
        if pre_pct <_PRE_UPTREND_PCT :
            continue 

            # 向下突破楔形下轨
        lower_at_end =intercept_l +slope_l *x_troughs [-1 ]
        breakout_idx =None 
        for k in range (pattern_end +1 ,min (n ,pattern_end +6 )):
            if closes [k ]<lower_at_end :
                breakout_idx =k 
                break 

        confidence =_calc_confidence (
        pre_pct ,width_end /width_start ,vol_shrink ,breakout_idx ,
        )
        results .append (PatternResult (
        pattern_type =PatternType .RISING_WEDGE ,
        start_idx =pattern_start ,
        end_idx =pattern_end ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =(
        f"prior advance {pre_pct :.1%}, convergence {width_end /width_start :.1%}, "
        f"{'volume contracting [y]'if vol_shrink else 'volume not contracting [!]'}"
        ),
        ))
        break 

    return results 


def _calc_confidence (
pre_pct :float ,convergence_ratio :float ,
vol_shrink :bool ,breakout_idx :int |None ,
)->float :
    score =0.0 
    score +=min (pre_pct /0.25 ,1.0 )*0.20 
    score +=(1 -convergence_ratio )*0.25 
    score +=0.30 if vol_shrink else 0.0 # 量缩权重高，是关键条件
    score +=0.25 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
