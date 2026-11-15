"""
High Tight Flag（高位紧密旗形）检测

形态特征：
  - 前置：近期大幅上涨（25根K线内涨幅 >= 40%）
  - 旗面：之后 5–15 根K线内，振幅 < 10%（高紧密）
  - 突破旗面高点继续上涨
  - 强势股特有形态，信号强度高
"""

import logging 

import numpy as np 
import pandas as pd 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_SURGE_BARS =25 # 前置急涨检测窗口
_SURGE_MIN_PCT =0.40 # 前置急涨最小幅度（40%）
_FLAG_MIN_BARS =5 
_FLAG_MAX_BARS =15 
_FLAG_MAX_RANGE =0.10 # 旗面振幅不超过10%
_BREAKOUT_CONFIRM =3 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 High Tight Flag 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_SURGE_BARS +_FLAG_MIN_BARS +2 :
        return results 

    closes =df ["close"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    start =max (0 ,n -lookback )

    for surge_end in range (start +_SURGE_BARS ,n -_FLAG_MIN_BARS ):
    # ── 前置急涨检测 ──────────────────────────────────────────────────────
        surge_start =surge_end -_SURGE_BARS 
        surge_low =closes [surge_start :surge_end +1 ].min ()
        surge_pct =(closes [surge_end ]-surge_low )/surge_low 
        if surge_pct <_SURGE_MIN_PCT :
            continue 

            # ── 旗面检测 ──────────────────────────────────────────────────────────
        for flag_len in range (_FLAG_MIN_BARS ,_FLAG_MAX_BARS +1 ):
            flag_end =surge_end +flag_len 
            if flag_end >=n :
                break 

            flag_highs =highs [surge_end :flag_end +1 ]
            flag_lows =lows [surge_end :flag_end +1 ]

            flag_high =flag_highs .max ()
            flag_low =flag_lows .min ()
            flag_range =(flag_high -flag_low )/flag_low 

            if flag_range >_FLAG_MAX_RANGE :
                continue 

                # 旗面不应大幅下跌（收盘价不低于旗杆顶部的90%）
            flag_closes =closes [surge_end :flag_end +1 ]
            if flag_closes .min ()<closes [surge_end ]*0.90 :
                continue 

                # 突破旗面高点
            breakout_idx =None 
            for k in range (flag_end +1 ,min (n ,flag_end +_BREAKOUT_CONFIRM +1 )):
                if closes [k ]>flag_high :
                    breakout_idx =k 
                    break 

            confidence =_calc_confidence (surge_pct ,flag_range ,flag_len ,breakout_idx )
            results .append (PatternResult (
            pattern_type =PatternType .HIGH_TIGHT_FLAG ,
            start_idx =surge_start ,
            end_idx =flag_end ,
            breakout_idx =breakout_idx ,
            confidence =confidence ,
            notes =f"surge {surge_pct :.1%}, flag range {flag_range :.1%}, {flag_len } bars",
            ))
            break # 每个旗杆只取最短有效旗面

    return results 


def _calc_confidence (surge_pct :float ,flag_range :float ,
flag_len :int ,breakout_idx :int |None )->float :
    score =0.0 
    score +=min (surge_pct /0.80 ,1.0 )*0.35 # 急涨越猛越好
    score +=(1 -flag_range /_FLAG_MAX_RANGE )*0.25 # 旗面越紧密越好
    score +=(1 -flag_len /_FLAG_MAX_BARS )*0.20 # 旗面越短越好
    score +=0.20 if breakout_idx is not None else 0.0 
    return round (min (score ,1.0 ),2 )
