"""
Bull Pennant（看涨三角旗）检测

形态特征：
  - 前置：近期急涨（旗杆）
  - 旗杆后形成小型收敛三角：高点下降、低点上升
  - 持续 10–20 根K线
  - 向上突破三角上轨
  - 收敛期缩量，突破时放量
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .stats import linregress 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_POLE_MIN_BARS =5 
_POLE_MAX_BARS =15 
_POLE_MIN_PCT =0.10 
_PENNANT_MIN_BARS =10 
_PENNANT_MAX_BARS =20 
_VOL_SHRINK_RATIO =0.70 # 收敛期均量 < 旗杆均量 × 70%
_BREAKOUT_VOL_RATIO =1.20 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Bull Pennant 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <lookback :
        return results 

    closes =df ["close"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    volumes =df ["volume"].values 
    start =n -lookback 

    for pole_end in range (start +_POLE_MIN_BARS ,n -_PENNANT_MIN_BARS ):
    # ── 寻找旗杆 ──────────────────────────────────────────────────────────
        best_pole_start =None 
        best_pole_pct =0.0 
        for pole_len in range (_POLE_MIN_BARS ,_POLE_MAX_BARS +1 ):
            pole_start =pole_end -pole_len 
            if pole_start <start :
                break 
            pct =(closes [pole_end ]-closes [pole_start ])/closes [pole_start ]
            if pct >=_POLE_MIN_PCT and pct >best_pole_pct :
                best_pole_pct =pct 
                best_pole_start =pole_start 

        if best_pole_start is None :
            continue 

        pole_vol_mean =volumes [best_pole_start :pole_end ].mean ()

        # ── 寻找三角旗面 ──────────────────────────────────────────────────────
        for pennant_len in range (_PENNANT_MIN_BARS ,_PENNANT_MAX_BARS +1 ):
            pennant_end =pole_end +pennant_len 
            if pennant_end >=n :
                break 

            p_highs =highs [pole_end :pennant_end +1 ]
            p_lows =lows [pole_end :pennant_end +1 ]
            p_vols =volumes [pole_end :pennant_end +1 ]
            x =np .arange (len (p_highs ))

            slope_h ,intercept_h ,*_ =linregress (x ,p_highs )
            slope_l ,intercept_l ,*_ =linregress (x ,p_lows )

            # 收敛条件：高点下降（负斜率）、低点上升（正斜率）
            if slope_h >=0 or slope_l <=0 :
                continue 

                # 三角旗末端宽度应小于起始宽度（收敛验证）
            width_start =p_highs [0 ]-p_lows [0 ]
            width_end =(intercept_h +slope_h *x [-1 ])-(intercept_l +slope_l *x [-1 ])
            if width_end >=width_start *0.5 :
                continue 

                # 成交量萎缩
            pennant_vol_mean =p_vols .mean ()
            if pennant_vol_mean >=pole_vol_mean *_VOL_SHRINK_RATIO :
                continue 

                # ── 突破检测 ──────────────────────────────────────────────────────
            upper_at_end =intercept_h +slope_h *x [-1 ]
            breakout_idx =None 
            for k in range (1 ,min (6 ,n -pennant_end )):
                idx =pennant_end +k 
                if closes [idx ]>upper_at_end :
                    if volumes [idx ]>pennant_vol_mean *_BREAKOUT_VOL_RATIO :
                        breakout_idx =idx 
                        break 

            confidence =_calc_confidence (best_pole_pct ,width_end /width_start ,
            pennant_vol_mean /pole_vol_mean ,breakout_idx )
            results .append (PatternResult (
            pattern_type =PatternType .BULL_PENNANT ,
            start_idx =best_pole_start ,
            end_idx =pennant_end ,
            breakout_idx =breakout_idx ,
            confidence =confidence ,
            notes =f"pole gain {best_pole_pct :.1%}, pennant {pennant_len } bars",
            ))
            break 

    return results 


def _calc_confidence (pole_pct :float ,convergence_ratio :float ,
vol_ratio :float ,breakout_idx :int |None )->float :
    score =0.0 
    score +=min (pole_pct /0.30 ,1.0 )*0.30 
    score +=(1 -convergence_ratio )*0.25 
    score +=(1 -vol_ratio )*0.25 
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (score ,1.0 ),2 )
