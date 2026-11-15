"""
Measured Move Down（量度跌幅 / 等距下跌）检测

形态特征：
  - 第一段下跌：明确的急跌段（A→B）
  - 整理段：小幅反弹或横盘（B→C），回升幅度 < 第一段跌幅的 50%
  - 第二段下跌：从整理段高点（C）开始，跌幅参考第一段（C→D ≈ A→B）
  - 第二段跌幅通常为第一段的 0.8–1.2 倍（等距）
"""

import logging 

import numpy as np 
import pandas as pd 
from scipy .signal import argrelextrema 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_LEG1_MIN_BARS =5 
_LEG1_MAX_BARS =30 
_LEG1_MIN_PCT =0.08 # 第一段最小跌幅
_CORRECTION_MIN_BARS =5 
_CORRECTION_MAX_BARS =30 
_CORRECTION_MAX_RETRACE =0.50 # 整理段回升不超过第一段跌幅的50%
_LEG2_RATIO_MIN =0.80 # 第二段跌幅 >= 第一段 × 80%
_LEG2_RATIO_MAX =1.20 # 第二段跌幅 <= 第一段 × 120%


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Measured Move Down 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_LEG1_MIN_BARS +_CORRECTION_MIN_BARS +_LEG1_MIN_BARS +5 :
        return results 

    closes =df ["close"].values 
    highs =df ["high"].values 
    lows =df ["low"].values 
    start =max (0 ,n -lookback )

    order =3 
    peak_idxs =argrelextrema (highs ,np .greater ,order =order )[0 ]
    trough_idxs =argrelextrema (lows ,np .less ,order =order )[0 ]
    peak_idxs =peak_idxs [peak_idxs >=start ]
    trough_idxs =trough_idxs [trough_idxs >=start ]

    if len (peak_idxs )<2 or len (trough_idxs )<2 :
        return results 

        # 枚举：A（高点）→ B（低点）→ C（整理高点）→ D（当前或新低点）
    for a_i in range (len (peak_idxs )-1 ,-1 ,-1 ):
        a_idx =int (peak_idxs [a_i ])

        # 找 B：A 之后的第一个低点
        b_candidates =trough_idxs [trough_idxs >a_idx ]
        if len (b_candidates )==0 :
            continue 

        for b_idx in b_candidates [:3 ]:
            b_idx =int (b_idx )
            leg1_bars =b_idx -a_idx 
            if leg1_bars <_LEG1_MIN_BARS or leg1_bars >_LEG1_MAX_BARS :
                continue 

            leg1_pct =(closes [a_idx ]-closes [b_idx ])/closes [a_idx ]
            if leg1_pct <_LEG1_MIN_PCT :
                continue 

            leg1_drop =closes [a_idx ]-closes [b_idx ]

            # 找 C：B 之后的整理高点
            c_candidates =peak_idxs [
            (peak_idxs >b_idx )&
            (peak_idxs <=b_idx +_CORRECTION_MAX_BARS )
            ]
            if len (c_candidates )==0 :
                continue 

            for c_idx in c_candidates [:3 ]:
                c_idx =int (c_idx )
                correction_bars =c_idx -b_idx 
                if correction_bars <_CORRECTION_MIN_BARS :
                    continue 

                correction_rise =closes [c_idx ]-closes [b_idx ]
                if correction_rise >leg1_drop *_CORRECTION_MAX_RETRACE :
                    continue # 整理段回升过多，不符合

                    # 找 D：C 之后的低点，检验第二段跌幅
                d_candidates =trough_idxs [
                (trough_idxs >c_idx )&
                (trough_idxs <=c_idx +_LEG1_MAX_BARS )
                ]
                if len (d_candidates )==0 :
                # 第二段尚未完成，检查当前价格是否已下跌
                    current_drop =closes [c_idx ]-closes [-1 ]
                    ratio =current_drop /leg1_drop if leg1_drop >0 else 0 
                    if ratio >=_LEG2_RATIO_MIN *0.5 :
                    # 第二段进行中
                        confidence =_calc_confidence (leg1_pct ,ratio ,None )
                        results .append (PatternResult (
                        pattern_type =PatternType .MEASURED_MOVE_DOWN ,
                        start_idx =a_idx ,
                        end_idx =int (c_idx ),
                        breakout_idx =None ,
                        confidence =confidence ,
                        notes =(
                        f"first leg decline {leg1_pct :.1%}, "
                        f"consolidation bounce {correction_rise /leg1_drop :.1%}, "
                        f"second leg in progress"
                        ),
                        ))
                    continue 

                for d_idx in d_candidates [:2 ]:
                    d_idx =int (d_idx )
                    leg2_drop =closes [c_idx ]-closes [d_idx ]
                    ratio =leg2_drop /leg1_drop if leg1_drop >0 else 0 

                    if _LEG2_RATIO_MIN <=ratio <=_LEG2_RATIO_MAX :
                        confidence =_calc_confidence (leg1_pct ,ratio ,d_idx )
                        results .append (PatternResult (
                        pattern_type =PatternType .MEASURED_MOVE_DOWN ,
                        start_idx =a_idx ,
                        end_idx =d_idx ,
                        breakout_idx =d_idx ,
                        confidence =confidence ,
                        notes =(
                        f"first leg decline {leg1_pct :.1%}, "
                        f"consolidation bounce {correction_rise /leg1_drop :.1%}, "
                        f"second leg ratio {ratio :.1%}"
                        ),
                        ))
                        break 

            if results :
                break 
        if results :
            break 

    return results 


def _calc_confidence (leg1_pct :float ,leg2_ratio :float ,
d_idx :int |None )->float :
    score =0.0 
    score +=min (leg1_pct /0.20 ,1.0 )*0.30 
    # 第二段越接近1.0倍越好
    ratio_score =max (0 ,1 -abs (leg2_ratio -1.0 )/0.20 )
    score +=ratio_score *0.50 
    score +=0.20 if d_idx is not None else 0.0 
    return round (min (score ,1.0 ),2 )
