"""
Head and Shoulders Top（头肩顶）检测  ★★★ 第一梯队

学术依据：
  - Lo et al. (2000) 等多篇论文确认统计显著性
  - Bulkowski: 完成率约 83%，破颈线后平均跌幅 -16%

形态特征：
  - 前置：明确上涨趋势
  - 左肩：上涨后回调形成第一个高点
  - 头部：突破左肩高点后回调，形成最高点
  - 右肩：反弹未超过头部，高度接近左肩，再次回落
  - 颈线：连接左肩低点和头部右侧低点的支撑线
  - 突破：收盘价跌破颈线，成交量放大
  - 右肩成交量通常小于左肩（量能萎缩）
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_BARS =40 # 整个形态最少K线数
_MAX_BARS =150 # 整个形态最多K线数
_SHOULDER_SYM_TOL =0.15 # 左右肩高度对称容差（15%）
_NECKLINE_SLOPE_MAX =0.03 # 颈线斜率上限（近水平）
_HEAD_MIN_ABOVE =0.03 # 头部至少高于肩部3%
_BREAKOUT_CONFIRM =3 # 突破确认K线数
_PRE_UPTREND_PCT =0.15 # 前置上涨幅度


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Head and Shoulders Top 形态。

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
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    trough_idxs =argrelextrema (lows ,np .less ,order =order )[0 ]
    peak_idxs =peak_idxs [peak_idxs >=start ]
    trough_idxs =trough_idxs [trough_idxs >=start ]

    if len (peak_idxs )<3 or len (trough_idxs )<2 :
        return results 

        # 枚举三个相邻高点作为左肩、头、右肩
    for i in range (len (peak_idxs )-2 ):
        ls_idx =int (peak_idxs [i ])# 左肩
        hd_idx =int (peak_idxs [i +1 ])# 头
        rs_idx =int (peak_idxs [i +2 ])# 右肩

        bar_count =rs_idx -ls_idx 
        if bar_count <_MIN_BARS or bar_count >_MAX_BARS :
            continue 

        ls_h =highs [ls_idx ]
        hd_h =highs [hd_idx ]
        rs_h =highs [rs_idx ]

        # 头部必须高于两肩
        if hd_h <=ls_h *(1 +_HEAD_MIN_ABOVE ):
            continue 
        if hd_h <=rs_h *(1 +_HEAD_MIN_ABOVE ):
            continue 

            # 左右肩高度对称
        shoulder_diff =abs (ls_h -rs_h )/ls_h 
        if shoulder_diff >_SHOULDER_SYM_TOL :
            continue 

            # 找颈线：左肩右侧低点 和 头部右侧低点
        lt_candidates =trough_idxs [(trough_idxs >ls_idx )&(trough_idxs <hd_idx )]
        rt_candidates =trough_idxs [(trough_idxs >hd_idx )&(trough_idxs <rs_idx )]
        if len (lt_candidates )==0 or len (rt_candidates )==0 :
            continue 

        lt_idx =int (lt_candidates [np .argmin (lows [lt_candidates ])])
        rt_idx =int (rt_candidates [np .argmin (lows [rt_candidates ])])
        lt_l =lows [lt_idx ]
        rt_l =lows [rt_idx ]

        # 颈线近水平（斜率不能太陡）
        neckline_slope =(rt_l -lt_l )/(rt_idx -lt_idx +1e-9 )/lt_l 
        if abs (neckline_slope )>_NECKLINE_SLOPE_MAX :
            continue 

            # 前置上涨趋势
        pre_start =max (0 ,ls_idx -30 )
        pre_pct =(closes [ls_idx ]-closes [pre_start ])/closes [pre_start ]
        if pre_pct <_PRE_UPTREND_PCT :
            continue 

            # 右肩成交量应小于左肩（量能萎缩）
        ls_vol =volumes [max (0 ,ls_idx -3 ):ls_idx +3 ].mean ()
        rs_vol =volumes [max (0 ,rs_idx -3 ):rs_idx +3 ].mean ()
        vol_shrink =rs_vol <ls_vol # 不强制，但影响置信度

        # 颈线在右肩末端的值（用于突破判断）
        neckline_at_rs =lt_l +(rt_l -lt_l )*(rs_idx -lt_idx )/max (rt_idx -lt_idx ,1 )

        # 突破检测：跌破颈线
        breakout_idx =None 
        for k in range (rs_idx +1 ,min (n ,rs_idx +_BREAKOUT_CONFIRM +5 )):
            neckline_k =lt_l +(rt_l -lt_l )*(k -lt_idx )/max (rt_idx -lt_idx ,1 )
            if closes [k ]<neckline_k :
                breakout_idx =k 
                break 

        confidence =_calc_confidence (
        pre_pct ,shoulder_diff ,abs (neckline_slope ),
        vol_shrink ,breakout_idx ,
        )
        results .append (PatternResult (
        pattern_type =PatternType .HEAD_AND_SHOULDERS ,
        start_idx =ls_idx ,
        end_idx =rs_idx ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =(
        f"left shoulder {ls_h :.2f}, head {hd_h :.2f}, right shoulder {rs_h :.2f}, "
        f"neckline {lt_l :.2f}–{rt_l :.2f}, "
        f"{'volume contracting [y]'if vol_shrink else 'volume not contracting'}"
        ),
        ))
        break # 取最近一个有效形态

    return results 


def _calc_confidence (
pre_pct :float ,shoulder_sym :float ,neckline_slope :float ,
vol_shrink :bool ,breakout_idx :int |None ,
)->float :
    score =0.0 
    score +=min (pre_pct /0.30 ,1.0 )*0.20 # 前置趋势越强越好
    score +=(1 -shoulder_sym /0.15 )*0.25 # 两肩越对称越好
    score +=(1 -neckline_slope /0.03 )*0.15 # 颈线越水平越好
    score +=0.15 if vol_shrink else 0.0 # 右肩缩量加分
    score +=0.25 if breakout_idx is not None else 0.0 # 已破颈线加分
    return round (min (max (score ,0.0 ),1.0 ),2 )
