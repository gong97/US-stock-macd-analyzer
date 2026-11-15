"""
Rounding Bottom（圆弧底）检测  🟡 第二梯队

实战条件：
  - 时间跨度越长信号越强
  - 缺点是突破点模糊，A股中"假圆弧"较多
  - 用二次多项式拟合检验圆弧质量

形态特征：
  - 前置：下跌趋势
  - 价格缓慢下跌后缓慢回升，形成U形圆弧
  - 底部圆滑（二次多项式拟合 R² >= 0.75）
  - 持续 30–120 根K线（越长越可靠）
  - 成交量呈碗形（底部萎缩，两侧放大）
  - 突破：收盘价突破圆弧左侧起点水平（颈线）
"""

import logging 

import numpy as np 
import pandas as pd 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_MIN_BARS =30 
_MAX_BARS =120 
_R2_MIN =0.75 # 二次拟合最低 R²
_MAX_RETRACE =0.40 # 圆弧深度不超过起点的40%
_VOL_BOWL_RATIO =0.80 # 底部均量 < 两侧均量 × 80%（碗形量）
_BREAKOUT_CONFIRM =3 
_PRE_DOWNTREND_PCT =0.08 


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Rounding Bottom 形态。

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
    volumes =df ["volume"].values 
    start =max (0 ,n -lookback )

    # 滑动窗口扫描不同长度的圆弧
    for bar_count in range (_MIN_BARS ,min (_MAX_BARS ,n -start )+1 ,10 ):
        arc_end =n -1 
        arc_start =arc_end -bar_count 
        if arc_start <start :
            break 

        seg =closes [arc_start :arc_end +1 ]
        x =np .arange (len (seg ),dtype =float )

        # 二次多项式拟合
        coeffs =np .polyfit (x ,seg ,2 )
        if coeffs [0 ]<=0 :# 开口向上才是圆弧底
            continue 

        fitted =np .polyval (coeffs ,x )
        ss_res =np .sum ((seg -fitted )**2 )
        ss_tot =np .sum ((seg -seg .mean ())**2 )
        r2 =1 -ss_res /ss_tot if ss_tot >0 else 0 
        if r2 <_R2_MIN :
            continue 

            # 圆弧深度检查
        arc_high =max (seg [0 ],seg [-1 ])
        arc_low =seg .min ()
        depth_pct =(arc_high -arc_low )/arc_high 
        if depth_pct >_MAX_RETRACE :
            continue 
        if depth_pct <0.05 :# 太浅不算圆弧
            continue 

            # 前置下跌趋势
        pre_start =max (0 ,arc_start -20 )
        pre_pct =(closes [pre_start ]-closes [arc_start ])/closes [pre_start ]
        if pre_pct <_PRE_DOWNTREND_PCT :
            continue 

            # 成交量碗形检验
        third =bar_count //3 
        vol_seg =volumes [arc_start :arc_end +1 ]
        vol_left =vol_seg [:third ].mean ()
        vol_middle =vol_seg [third :2 *third ].mean ()
        vol_right =vol_seg [2 *third :].mean ()
        vol_bowl =(
        vol_middle <vol_left *_VOL_BOWL_RATIO and 
        vol_middle <vol_right *_VOL_BOWL_RATIO 
        )

        # 颈线：圆弧左侧起点价格
        neckline =closes [arc_start ]

        # 突破颈线
        breakout_idx =None 
        for k in range (arc_end +1 ,min (n ,arc_end +_BREAKOUT_CONFIRM +3 )):
            if closes [k ]>neckline :
                breakout_idx =k 
                break 

        confidence =_calc_confidence (r2 ,depth_pct ,bar_count ,vol_bowl ,breakout_idx )
        results .append (PatternResult (
        pattern_type =PatternType .ROUNDING_BOTTOM ,
        start_idx =arc_start ,
        end_idx =arc_end ,
        breakout_idx =breakout_idx ,
        confidence =confidence ,
        notes =(
        f"arc {bar_count } bars, R2={r2 :.2f}, "
        f"depth {depth_pct :.1%}, "
        f"{'volume bowl [y]'if vol_bowl else 'volume not bowl-shaped'}"
        ),
        ))
        break # 取最长有效圆弧

    return results 


def _calc_confidence (
r2 :float ,depth_pct :float ,bar_count :int ,
vol_bowl :bool ,breakout_idx :int |None ,
)->float :
    score =0.0 
    score +=r2 *0.30 # 拟合越好越可靠
    score +=min (bar_count /90 ,1.0 )*0.20 # 时间越长越强
    score +=min (depth_pct /0.20 ,1.0 )*0.15 # 深度适中
    score +=0.10 if vol_bowl else 0.0 
    score +=0.25 if breakout_idx is not None else 0.0 
    return round (min (max (score ,0.0 ),1.0 ),2 )
