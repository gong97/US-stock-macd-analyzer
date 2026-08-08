"""
Bear Flag（看跌旗形）检测

形态特征：
  - 前置：近期有急跌（旗杆），20根K线内跌幅 >= 10%
  - 旗杆：5–15根K线内快速下跌，跌幅 >= 10%
  - 旗面：旗杆后 10–25根K线内，价格在小幅向上倾斜通道内整理
          高点和低点都略微上升（正斜率），振幅 < 旗杆高度的 50%
  - 突破：收盘价跌破旗面下轨
  - 成交量：旗面期间成交量萎缩（< 旗杆期间均量的 70%），突破时放量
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
_POLE_MIN_PCT =0.10 # 旗杆最小跌幅
_FLAG_MIN_BARS =10 
_FLAG_MAX_BARS =25 
_FLAG_MAX_RETRACE =0.50 # 旗面振幅不超过旗杆高度的50%
_FLAG_VOL_RATIO =0.70 # 旗面均量 < 旗杆均量 × 70%
_BREAKOUT_VOL_RATIO =1.20 # 突破时成交量 > 旗面均量 × 120%


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Bear Flag 形态。

    Args:
        df:       包含 open/high/low/close/volume 列、以日期为索引的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表，未检测到则返回空列表。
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

    for pole_end in range (start +_POLE_MIN_BARS ,n -_FLAG_MIN_BARS ):
    # ── 寻找旗杆（急跌段）────────────────────────────────────────────────
        best_pole_start =None 
        best_pole_pct =0.0 

        for pole_len in range (_POLE_MIN_BARS ,_POLE_MAX_BARS +1 ):
            pole_start =pole_end -pole_len 
            if pole_start <start :
                break 
            pct =(closes [pole_start ]-closes [pole_end ])/closes [pole_start ]# 跌幅为正
            if pct >=_POLE_MIN_PCT and pct >best_pole_pct :
                best_pole_pct =pct 
                best_pole_start =pole_start 

        if best_pole_start is None :
            continue 

        pole_vol_mean =volumes [best_pole_start :pole_end ].mean ()
        pole_height =closes [best_pole_start ]-closes [pole_end ]# 旗杆高度（正值）

        # ── 寻找旗面（向上倾斜整理）──────────────────────────────────────────
        for flag_len in range (_FLAG_MIN_BARS ,_FLAG_MAX_BARS +1 ):
            flag_end =pole_end +flag_len 
            if flag_end >=n :
                break 

            flag_highs =highs [pole_end :flag_end +1 ]
            flag_lows =lows [pole_end :flag_end +1 ]
            flag_vols =volumes [pole_end :flag_end +1 ]

            # 旗面振幅检查
            flag_range =flag_highs .max ()-flag_lows .min ()
            if flag_range >pole_height *_FLAG_MAX_RETRACE :
                continue 

                # 旗面高点和低点都应略微上升（正斜率）
            x =np .arange (len (flag_highs ))
            slope_h ,*_ =linregress (x ,flag_highs )
            slope_l ,*_ =linregress (x ,flag_lows )
            if slope_h <=0 or slope_l <=0 :
                continue 

                # 成交量萎缩
            flag_vol_mean =flag_vols .mean ()
            if flag_vol_mean >=pole_vol_mean *_FLAG_VOL_RATIO :
                continue 

                # ── 向下突破检测 ──────────────────────────────────────────────────
            lower_channel_end =flag_lows [0 ]+slope_l *(len (flag_lows )-1 )
            breakout_idx =None 
            for k in range (1 ,min (6 ,n -flag_end )):
                idx =flag_end +k 
                if closes [idx ]<lower_channel_end :
                    if volumes [idx ]>flag_vol_mean *_BREAKOUT_VOL_RATIO :
                        breakout_idx =idx 
                        break 

            confidence =_calc_confidence (best_pole_pct ,flag_range /pole_height ,
            flag_vol_mean /pole_vol_mean ,breakout_idx )
            results .append (PatternResult (
            pattern_type =PatternType .BEAR_FLAG ,
            start_idx =best_pole_start ,
            end_idx =flag_end ,
            breakout_idx =breakout_idx ,
            confidence =confidence ,
            notes =f"pole drop {best_pole_pct :.1%}, flag {flag_len } bars",
            ))
            break 

    return results 


def _calc_confidence (pole_pct :float ,retrace_ratio :float ,
vol_ratio :float ,breakout_idx :int |None )->float :
    score =0.0 
    score +=min (pole_pct /0.30 ,1.0 )*0.30 
    score +=(1 -retrace_ratio )*0.25 
    score +=(1 -vol_ratio )*0.25 
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (score ,1.0 ),2 )
