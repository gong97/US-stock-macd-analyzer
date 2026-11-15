"""
Double Bottom（双底 / W底）检测  ★★★ 第一梯队

学术依据：
  - 出现频率高、识别清晰
  - Bulkowski: 完成率约 78%，平均涨幅 +35%

形态特征：
  - 前置：明确下跌趋势
  - 第一底：下跌至低点后反弹
  - 第二底：回落至接近第一底（允许 3% 误差），再次反弹
  - 颈线：两底之间的高点水平线
  - 突破：收盘价突破颈线，成交量放大
  - 第二底成交量通常小于第一底（量能萎缩是加分项）
  - 两底间距：15–80 根K线
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_TROUGH_DIST =15 
_MAX_TROUGH_DIST =80 
_TROUGH_HEIGHT_TOL =0.03 # 两底高度容差（3%）
_NECKLINE_RETRACE_MIN =0.05 # 颈线反弹至少5%
_BREAKOUT_CONFIRM =3 
_PRE_DOWNTREND_PCT =0.12 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Double Bottom 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_MIN_TROUGH_DIST +10 :
        return results 

    closes =df ["close"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    volumes =df ["volume"].values 
    start =max (0 ,n -lookback )

    order =4 
    trough_idxs =argrelextrema (lows ,np .less ,order =order )[0 ]
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    trough_idxs =trough_idxs [trough_idxs >=start ]
    peak_idxs =peak_idxs [peak_idxs >=start ]

    if len (trough_idxs )<2 :
        return results 

        # 从最近的低点往前枚举双底
    for j in range (len (trough_idxs )-1 ,0 ,-1 ):
        t2_idx =int (trough_idxs [j ])# 第二底（较近）
        t1_idx =int (trough_idxs [j -1 ])# 第一底（较远）

        dist =t2_idx -t1_idx 
        if dist <_MIN_TROUGH_DIST or dist >_MAX_TROUGH_DIST :
            continue 

        t1_l =lows [t1_idx ]
        t2_l =lows [t2_idx ]

        # 两底高度相近
        height_diff =abs (t1_l -t2_l )/t1_l 
        if height_diff >_TROUGH_HEIGHT_TOL :
            continue 

            # 颈线：两底之间的最高点
        between_peaks =peak_idxs [(peak_idxs >t1_idx )&(peak_idxs <t2_idx )]
        if len (between_peaks )==0 :
            neckline =highs [t1_idx :t2_idx +1 ].max ()
            neck_idx =int (np .argmax (highs [t1_idx :t2_idx +1 ]))+t1_idx 
        else :
            neck_idx =int (between_peaks [np .argmax (highs [between_peaks ])])
            neckline =highs [neck_idx ]

            # 颈线反弹幅度
        avg_bottom =(t1_l +t2_l )/2 
        retrace_pct =(neckline -avg_bottom )/avg_bottom 
        if retrace_pct <_NECKLINE_RETRACE_MIN :
            continue 

            # 前置下跌趋势
        pre_start =max (0 ,t1_idx -25 )
        pre_pct =(closes [pre_start ]-closes [t1_idx ])/closes [pre_start ]
        if pre_pct <_PRE_DOWNTREND_PCT :
            continue 

            # 第二底成交量应小于第一底
        t1_vol =volumes [max (0 ,t1_idx -2 ):t1_idx +3 ].mean ()
        t2_vol =volumes [max (0 ,t2_idx -2 ):t2_idx +3 ].mean ()
        vol_shrink =t2_vol <t1_vol 

        # 突破颈线（向上）
        breakout_idx =None 
        for k in range (t2_idx +1 ,min (n ,t2_idx +_BREAKOUT_CONFIRM +5 )):
            if closes [k ]>neckline :
                breakout_idx =k 
                break 

        confidence =_calc_confidence (
        pre_pct ,height_diff ,retrace_pct ,vol_shrink ,breakout_idx ,
        )
        results .append (PatternResult (
        pattern_type =PatternType .DOUBLE_BOTTOM ,
        start_idx =t1_idx ,
        end_idx =t2_idx ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =(
        f"first bottom {t1_l :.2f}, second bottom {t2_l :.2f}, "
        f"neckline {neckline :.2f}, bounce {retrace_pct :.1%}, "
        f"{'volume contracting [y]'if vol_shrink else 'volume not contracting'}"
        ),
        ))
        break 

    return results 


def _calc_confidence (
pre_pct :float ,height_diff :float ,retrace_pct :float ,
vol_shrink :bool ,breakout_idx :int |None ,
)->float :
    score =0.0 
    score +=min (pre_pct /0.25 ,1.0 )*0.20 
    score +=(1 -height_diff /0.03 )*0.20 
    score +=min (retrace_pct /0.15 ,1.0 )*0.20 
    score +=0.15 if vol_shrink else 0.0 
    score +=0.25 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
