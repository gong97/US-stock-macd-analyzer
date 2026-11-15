"""
Inverse Head and Shoulders（头肩底）检测  ★★★ 第一梯队

学术依据：
  - 与头肩顶同等学术证据强度
  - Bulkowski: 完成率约 89%，突破颈线后平均涨幅 +38%

形态特征：
  - 前置：明确下跌趋势
  - 左肩：下跌后反弹形成第一个低点
  - 头部：跌破左肩低点后反弹，形成最低点
  - 右肩：回落未跌破头部，低点接近左肩，再次反弹
  - 颈线：连接左肩高点和头部右侧高点的阻力线
  - 突破：收盘价突破颈线，成交量放大
  - 右肩成交量通常小于左肩，突破时放量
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
_SHOULDER_SYM_TOL =0.15 # 左右肩低点对称容差（15%）
_NECKLINE_SLOPE_MAX =0.03 # 颈线斜率上限（近水平）
_HEAD_MIN_BELOW =0.03 # 头部至少低于肩部3%
_BREAKOUT_CONFIRM =3 
_PRE_DOWNTREND_PCT =0.12 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Inverse Head and Shoulders 形态。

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

    order =5 
    trough_idxs =argrelextrema (lows ,np .less ,order =order )[0 ]
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    trough_idxs =trough_idxs [trough_idxs >=start ]
    peak_idxs =peak_idxs [peak_idxs >=start ]

    if len (trough_idxs )<3 or len (peak_idxs )<2 :
        return results 

        # 枚举三个相邻低点作为左肩、头、右肩
    for i in range (len (trough_idxs )-2 ):
        ls_idx =int (trough_idxs [i ])# 左肩
        hd_idx =int (trough_idxs [i +1 ])# 头
        rs_idx =int (trough_idxs [i +2 ])# 右肩

        bar_count =rs_idx -ls_idx 
        if bar_count <_MIN_BARS or bar_count >_MAX_BARS :
            continue 

        ls_l =lows [ls_idx ]
        hd_l =lows [hd_idx ]
        rs_l =lows [rs_idx ]

        # 头部必须低于两肩
        if hd_l >=ls_l *(1 -_HEAD_MIN_BELOW ):
            continue 
        if hd_l >=rs_l *(1 -_HEAD_MIN_BELOW ):
            continue 

            # 左右肩低点对称
        shoulder_diff =abs (ls_l -rs_l )/ls_l 
        if shoulder_diff >_SHOULDER_SYM_TOL :
            continue 

            # 颈线：左肩右侧高点 和 头部右侧高点
        lp_candidates =peak_idxs [(peak_idxs >ls_idx )&(peak_idxs <hd_idx )]
        rp_candidates =peak_idxs [(peak_idxs >hd_idx )&(peak_idxs <rs_idx )]
        if len (lp_candidates )==0 or len (rp_candidates )==0 :
            continue 

        lp_idx =int (lp_candidates [np .argmax (highs [lp_candidates ])])
        rp_idx =int (rp_candidates [np .argmax (highs [rp_candidates ])])
        lp_h =highs [lp_idx ]
        rp_h =highs [rp_idx ]

        # 颈线近水平
        neckline_slope =(rp_h -lp_h )/(rp_idx -lp_idx +1e-9 )/lp_h 
        if abs (neckline_slope )>_NECKLINE_SLOPE_MAX :
            continue 

            # 前置下跌趋势
        pre_start =max (0 ,ls_idx -30 )
        pre_pct =(closes [pre_start ]-closes [ls_idx ])/closes [pre_start ]
        if pre_pct <_PRE_DOWNTREND_PCT :
            continue 

            # 右肩成交量应小于左肩
        ls_vol =volumes [max (0 ,ls_idx -3 ):ls_idx +3 ].mean ()
        rs_vol =volumes [max (0 ,rs_idx -3 ):rs_idx +3 ].mean ()
        vol_shrink =rs_vol <ls_vol 

        # 颈线在右肩末端的值
        neckline_at_rs =lp_h +(rp_h -lp_h )*(rs_idx -lp_idx )/max (rp_idx -lp_idx ,1 )

        # 突破颈线（向上）
        breakout_idx =None 
        for k in range (rs_idx +1 ,min (n ,rs_idx +_BREAKOUT_CONFIRM +5 )):
            neckline_k =lp_h +(rp_h -lp_h )*(k -lp_idx )/max (rp_idx -lp_idx ,1 )
            if closes [k ]>neckline_k :
            # 突破时放量加分
                breakout_idx =k 
                break 

        confidence =_calc_confidence (
        pre_pct ,shoulder_diff ,abs (neckline_slope ),
        vol_shrink ,breakout_idx ,
        )
        results .append (PatternResult (
        pattern_type =PatternType .INVERSE_HEAD_AND_SHOULDERS ,
        start_idx =ls_idx ,
        end_idx =rs_idx ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =(
        f"left shoulder {ls_l :.2f}, head {hd_l :.2f}, right shoulder {rs_l :.2f}, "
        f"neckline {lp_h :.2f}–{rp_h :.2f}, "
        f"{'volume contracting [y]'if vol_shrink else 'volume not contracting'}"
        ),
        ))
        break 

    return results 


def _calc_confidence (
pre_pct :float ,shoulder_sym :float ,neckline_slope :float ,
vol_shrink :bool ,breakout_idx :int |None ,
)->float :
    score =0.0 
    score +=min (pre_pct /0.25 ,1.0 )*0.20 
    score +=(1 -shoulder_sym /0.15 )*0.25 
    score +=(1 -neckline_slope /0.03 )*0.15 
    score +=0.15 if vol_shrink else 0.0 
    score +=0.25 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
