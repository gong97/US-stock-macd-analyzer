"""
Cup and Handle（杯柄形态）检测

形态特征：
  - 杯：圆弧形回调，从高点回调不超过 35%，底部圆滑（二次多项式拟合）
        持续 30–90 根K线
  - 柄：杯口右侧小幅回调（< 杯深的 50%），持续 5–20 根K线，成交量萎缩
  - 突破杯口水平线继续上涨
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_CUP_MIN_BARS =30 
_CUP_MAX_BARS =90 
_CUP_MAX_RETRACE =0.35 # 杯深不超过左侧高点的35%
_CUP_ROUNDNESS_R2 =0.70 # 二次多项式拟合 R² 阈值
_HANDLE_MIN_BARS =5 
_HANDLE_MAX_BARS =20 
_HANDLE_MAX_RETRACE =0.50 # 柄回调不超过杯深的50%
_HANDLE_VOL_RATIO =0.80 # 柄期间成交量 < 杯期间均量 × 80%


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Cup and Handle 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_CUP_MIN_BARS +_HANDLE_MIN_BARS +10 :
        return results 

    closes =df ["close"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    volumes =df ["volume"].values 
    start =max (0 ,n -lookback )

    order =5 
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    peak_idxs =peak_idxs [peak_idxs >=start ]

    if len (peak_idxs )<2 :
        return results 

        # 尝试相邻高点对作为杯口左右两侧
    for right_i in range (len (peak_idxs )-1 ,0 ,-1 ):
        right_peak =int (peak_idxs [right_i ])
        left_peak =int (peak_idxs [right_i -1 ])

        cup_bars =right_peak -left_peak 
        if cup_bars <_CUP_MIN_BARS or cup_bars >_CUP_MAX_BARS :
            continue 

        left_price =highs [left_peak ]
        right_price =highs [right_peak ]

        # 杯口两侧高度相近（右侧不低于左侧的90%）
        if right_price <left_price *0.90 :
            continue 

        cup_low =lows [left_peak :right_peak +1 ].min ()
        cup_depth =left_price -cup_low 
        if cup_depth /left_price >_CUP_MAX_RETRACE :
            continue 

            # 圆弧底检验：用二次多项式拟合杯底区域
        cup_closes =closes [left_peak :right_peak +1 ]
        x =np .arange (len (cup_closes ))
        coeffs =np .polyfit (x ,cup_closes ,2 )
        if coeffs [0 ]<=0 :# 开口向上才是圆弧底
            continue 
        fitted =np .polyval (coeffs ,x )
        ss_res =np .sum ((cup_closes -fitted )**2 )
        ss_tot =np .sum ((cup_closes -cup_closes .mean ())**2 )
        r2 =1 -ss_res /ss_tot if ss_tot >0 else 0 
        if r2 <_CUP_ROUNDNESS_R2 :
            continue 

        cup_vol_mean =volumes [left_peak :right_peak +1 ].mean ()

        # ── 寻找柄 ────────────────────────────────────────────────────────────
        for handle_len in range (_HANDLE_MIN_BARS ,_HANDLE_MAX_BARS +1 ):
            handle_end =right_peak +handle_len 
            if handle_end >=n :
                break 

            handle_closes =closes [right_peak :handle_end +1 ]
            handle_lows =lows [right_peak :handle_end +1 ]
            handle_vols =volumes [right_peak :handle_end +1 ]

            handle_low =handle_lows .min ()
            handle_retrace =(right_price -handle_low )/cup_depth 
            if handle_retrace >_HANDLE_MAX_RETRACE :
                continue 

            handle_vol_mean =handle_vols .mean ()
            if handle_vol_mean >=cup_vol_mean *_HANDLE_VOL_RATIO :
                continue 

                # 突破杯口
            cup_rim =max (left_price ,right_price )
            breakout_idx =None 
            for k in range (handle_end +1 ,min (n ,handle_end +6 )):
                if closes [k ]>cup_rim :
                    breakout_idx =k 
                    break 

            confidence =_calc_confidence (r2 ,cup_depth /left_price ,
            handle_retrace ,breakout_idx )
            results .append (PatternResult (
            pattern_type =PatternType .CUP_AND_HANDLE ,
            start_idx =left_peak ,
            end_idx =handle_end ,
            breakout_idx =breakout_idx ,
            confidence =confidence ,
            notes =f"cup depth {cup_depth /left_price :.1%}, arc R2 {r2 :.2f}, handle {handle_len } bars",
            ))
            break 

        if results :
            break 

    return results 


def _calc_confidence (r2 :float ,cup_depth_pct :float ,
handle_retrace :float ,breakout_idx :int |None )->float :
    score =0.0 
    score +=r2 *0.30 # 圆弧越好越高分
    score +=(1 -cup_depth_pct /0.35 )*0.25 # 回调越浅越好
    score +=(1 -handle_retrace )*0.25 # 柄越浅越好
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
