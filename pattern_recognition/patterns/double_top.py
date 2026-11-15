"""
Double Top（双顶 / M头）检测  ★★★ 第一梯队

学术依据：
  - 与头肩顶并列研究最多的反转形态
  - Bulkowski: 完成率约 76%，平均跌幅 -18%
  - 出现频率高、识别清晰

形态特征：
  - 前置：明确上涨趋势
  - 第一顶：上涨至高点后回调
  - 第二顶：反弹至接近第一顶高度（允许 3% 误差），再次回落
  - 颈线：两顶之间的低点水平线
  - 突破：收盘价跌破颈线，成交量放大
  - 第二顶成交量通常小于第一顶（量能萎缩是加分项）
  - 两顶间距：15–80 根K线（太近是噪音，太远不算同一形态）
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_PEAK_DIST =15 # 两顶最小间距（K线数）
_MAX_PEAK_DIST =80 # 两顶最大间距
_PEAK_HEIGHT_TOL =0.03 # 两顶高度容差（3%）
_NECKLINE_RETRACE_MIN =0.05 # 颈线回调至少5%（避免假双顶）
_BREAKOUT_CONFIRM =3 
_PRE_UPTREND_PCT =0.12 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Double Top 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_MIN_PEAK_DIST +10 :
        return results 

    closes =df ["close"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    volumes =df ["volume"].values 
    start =max (0 ,n -lookback )

    order =4 
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    trough_idxs =argrelextrema (lows ,np .less ,order =order )[0 ]
    peak_idxs =peak_idxs [peak_idxs >=start ]
    trough_idxs =trough_idxs [trough_idxs >=start ]

    if len (peak_idxs )<2 :
        return results 

        # 从最近的高点往前枚举双顶
    for j in range (len (peak_idxs )-1 ,0 ,-1 ):
        p2_idx =int (peak_idxs [j ])# 第二顶（较近）
        p1_idx =int (peak_idxs [j -1 ])# 第一顶（较远）

        dist =p2_idx -p1_idx 
        if dist <_MIN_PEAK_DIST or dist >_MAX_PEAK_DIST :
            continue 

        p1_h =highs [p1_idx ]
        p2_h =highs [p2_idx ]

        # 两顶高度相近
        height_diff =abs (p1_h -p2_h )/p1_h 
        if height_diff >_PEAK_HEIGHT_TOL :
            continue 

            # 颈线：两顶之间的最低点
        between_troughs =trough_idxs [(trough_idxs >p1_idx )&(trough_idxs <p2_idx )]
        if len (between_troughs )==0 :
        # 没有明确低点，用区间最低价
            neckline =lows [p1_idx :p2_idx +1 ].min ()
            neck_idx =int (np .argmin (lows [p1_idx :p2_idx +1 ]))+p1_idx 
        else :
            neck_idx =int (between_troughs [np .argmin (lows [between_troughs ])])
            neckline =lows [neck_idx ]

            # 颈线回调幅度（两顶到颈线的距离）
        avg_top =(p1_h +p2_h )/2 
        retrace_pct =(avg_top -neckline )/avg_top 
        if retrace_pct <_NECKLINE_RETRACE_MIN :
            continue 

            # 前置上涨趋势
        pre_start =max (0 ,p1_idx -25 )
        pre_pct =(closes [p1_idx ]-closes [pre_start ])/closes [pre_start ]
        if pre_pct <_PRE_UPTREND_PCT :
            continue 

            # 第二顶成交量应小于第一顶
        p1_vol =volumes [max (0 ,p1_idx -2 ):p1_idx +3 ].mean ()
        p2_vol =volumes [max (0 ,p2_idx -2 ):p2_idx +3 ].mean ()
        vol_shrink =p2_vol <p1_vol 

        # 突破颈线
        breakout_idx =None 
        for k in range (p2_idx +1 ,min (n ,p2_idx +_BREAKOUT_CONFIRM +5 )):
            if closes [k ]<neckline :
                breakout_idx =k 
                break 

        confidence =_calc_confidence (
        pre_pct ,height_diff ,retrace_pct ,vol_shrink ,breakout_idx ,
        )
        results .append (PatternResult (
        pattern_type =PatternType .DOUBLE_TOP ,
        start_idx =p1_idx ,
        end_idx =p2_idx ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =(
        f"first top {p1_h :.2f}, second top {p2_h :.2f}, "
        f"neckline {neckline :.2f}, pullback {retrace_pct :.1%}, "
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
    score +=(1 -height_diff /0.03 )*0.20 # 两顶越等高越好
    score +=min (retrace_pct /0.15 ,1.0 )*0.20 # 回调越深越明确
    score +=0.15 if vol_shrink else 0.0 
    score +=0.25 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
