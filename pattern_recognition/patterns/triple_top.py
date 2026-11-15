"""
Triple Top（三重顶）检测  🟡 第二梯队

实战条件：
  - 本质是头肩顶的变体（三个高度相近的高点）
  - 出现频率低，样本量不足
  - Bulkowski: 完成率约 77%，平均跌幅 -19.5%

形态特征：
  - 前置：明确上涨趋势
  - 三个高点高度相近（允许 3% 误差），无明显头部突出
  - 三个高点之间有两个低点（颈线区域）
  - 颈线：两个低点的平均水平
  - 突破：跌破颈线
  - 与头肩顶区别：三个顶高度相近，没有中间明显更高的头部
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_BARS =40 
_MAX_BARS =150 
_PEAK_HEIGHT_TOL =0.03 # 三顶高度容差（3%）
_MIN_PEAK_DIST =10 # 相邻顶最小间距
_NECKLINE_RETRACE_MIN =0.05 
_BREAKOUT_CONFIRM =3 
_PRE_UPTREND_PCT =0.12 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Triple Top 形态。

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

    order =4 
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    trough_idxs =argrelextrema (lows ,np .less ,order =order )[0 ]
    peak_idxs =peak_idxs [peak_idxs >=start ]
    trough_idxs =trough_idxs [trough_idxs >=start ]

    if len (peak_idxs )<3 :
        return results 

    for i in range (len (peak_idxs )-2 ):
        p1_idx =int (peak_idxs [i ])
        p2_idx =int (peak_idxs [i +1 ])
        p3_idx =int (peak_idxs [i +2 ])

        # 间距检查
        if p2_idx -p1_idx <_MIN_PEAK_DIST :
            continue 
        if p3_idx -p2_idx <_MIN_PEAK_DIST :
            continue 

        bar_count =p3_idx -p1_idx 
        if bar_count <_MIN_BARS or bar_count >_MAX_BARS :
            continue 

        p1_h =highs [p1_idx ]
        p2_h =highs [p2_idx ]
        p3_h =highs [p3_idx ]

        # 三顶高度相近（与头肩顶区别：没有明显更高的中间顶）
        avg_h =(p1_h +p2_h +p3_h )/3 
        if abs (p1_h -avg_h )/avg_h >_PEAK_HEIGHT_TOL :
            continue 
        if abs (p2_h -avg_h )/avg_h >_PEAK_HEIGHT_TOL :
            continue 
        if abs (p3_h -avg_h )/avg_h >_PEAK_HEIGHT_TOL :
            continue 

            # 颈线：两个低点的平均
        t1_candidates =trough_idxs [(trough_idxs >p1_idx )&(trough_idxs <p2_idx )]
        t2_candidates =trough_idxs [(trough_idxs >p2_idx )&(trough_idxs <p3_idx )]
        if len (t1_candidates )==0 or len (t2_candidates )==0 :
            continue 

        t1_idx =int (t1_candidates [np .argmin (lows [t1_candidates ])])
        t2_idx =int (t2_candidates [np .argmin (lows [t2_candidates ])])
        neckline =(lows [t1_idx ]+lows [t2_idx ])/2 

        # 颈线回调幅度
        retrace_pct =(avg_h -neckline )/avg_h 
        if retrace_pct <_NECKLINE_RETRACE_MIN :
            continue 

            # 前置上涨趋势
        pre_start =max (0 ,p1_idx -25 )
        pre_pct =(closes [p1_idx ]-closes [pre_start ])/closes [pre_start ]
        if pre_pct <_PRE_UPTREND_PCT :
            continue 

            # 突破颈线
        breakout_idx =None 
        for k in range (p3_idx +1 ,min (n ,p3_idx +_BREAKOUT_CONFIRM +5 )):
            if closes [k ]<neckline :
                breakout_idx =k 
                break 

        confidence =_calc_confidence (pre_pct ,retrace_pct ,breakout_idx )
        results .append (PatternResult (
        pattern_type =PatternType .TRIPLE_TOP ,
        start_idx =p1_idx ,
        end_idx =p3_idx ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =(
        f"three-top mean {avg_h :.2f}, neckline {neckline :.2f}, "
        f"pullback {retrace_pct :.1%}, prior advance {pre_pct :.1%}"
        ),
        ))
        break 

    return results 


def _calc_confidence (
pre_pct :float ,retrace_pct :float ,breakout_idx :int |None ,
)->float :
    score =0.0 
    score +=min (pre_pct /0.25 ,1.0 )*0.25 
    score +=min (retrace_pct /0.15 ,1.0 )*0.25 
    score +=0.25 # 三重顶本身稀有，基础分
    score +=0.25 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
