"""
Evening Star（黄昏星）检测  🟡 第二梯队

实战条件：
  - 三根K线组合比单根可靠
  - 中间需跳空，否则信号降级
  - 需在上涨趋势顶部出现

形态特征：
  - 前置：明确上涨趋势
  - 第一根：大阳线（实体 >= 平均实体的 1.2 倍）
  - 第二根：小实体（星线），开盘跳空高于第一根收盘（理想），
            实体小（< 第一根实体的 30%），可阴可阳
  - 第三根：大阴线，收盘深入第一根实体内（至少 50%）
  - 第三根成交量 > 第一根成交量（放量确认）
"""

import logging 

import numpy as np 
import pandas as pd 

from ..models import PatternResult ,PatternType 

logger =logging .getLogger (__name__ )

# ── 参数 ──────────────────────────────────────────────────────────────────────
_SCAN_BARS =10 
_PRE_UPTREND_BARS =20 
_PRE_UPTREND_PCT =0.10 
_STAR_MAX_BODY_RATIO =0.30 # 星线实体 < 第一根实体的30%
_THIRD_PENETRATE_MIN =0.50 # 第三根至少深入第一根实体50%
_GAP_REQUIRED =False # 跳空是加分项，不强制（A股跳空较少）
_AVG_BODY_BARS =10 # 计算平均实体的窗口


def detect (df :pd .DataFrame ,lookback :int =120 )->list [PatternResult ]:
    """
    在最近 lookback 根K线内检测 Evening Star 形态。

    Args:
        df:       包含 open/high/low/close/volume 列的 DataFrame。
        lookback: 检测回看窗口（交易日数）。

    Returns:
        检测到的 PatternResult 列表。
    """
    results :list [PatternResult ]=[]
    n =len (df )
    if n <_PRE_UPTREND_BARS +3 :
        return results 

    opens =df ["open"].values 
    closes =df ["close"].values 
    volumes =df ["volume"].values 
    start =max (2 ,n -_SCAN_BARS )

    for i in range (start ,n ):
        c1 ,o1 =closes [i -2 ],opens [i -2 ]# 第一根
        c2 ,o2 =closes [i -1 ],opens [i -1 ]# 第二根（星线）
        c3 ,o3 =closes [i ],opens [i ]# 第三根

        # 第一根：大阳线
        if c1 <=o1 :
            continue 
        body1 =c1 -o1 

        # 计算近期平均实体大小
        avg_start =max (0 ,i -_AVG_BODY_BARS -2 )
        avg_bodies =np .abs (closes [avg_start :i -1 ]-opens [avg_start :i -1 ])
        avg_body =avg_bodies .mean ()if len (avg_bodies )>0 else body1 
        if body1 <avg_body *1.0 :# 第一根需是较大阳线
            continue 

            # 第二根：星线（小实体）
        body2 =abs (c2 -o2 )
        if body2 >body1 *_STAR_MAX_BODY_RATIO :
            continue 

            # 跳空检测（加分项）
        has_gap =o2 >c1 # 星线开盘高于第一根收盘

        # 第三根：大阴线
        if c3 >=o3 :
            continue 
        body3 =o3 -c3 

        # 第三根深入第一根实体
        penetration =(c1 -c3 )/body1 if body1 >0 else 0 
        if penetration <_THIRD_PENETRATE_MIN :
            continue 

            # 前置上涨趋势
        pre_start =max (0 ,i -2 -_PRE_UPTREND_BARS )
        pre_pct =(c1 -closes [pre_start ])/closes [pre_start ]
        if pre_pct <_PRE_UPTREND_PCT :
            continue 

            # 第三根成交量 > 第一根成交量
        vol_confirm =volumes [i ]>volumes [i -2 ]

        confidence =_calc_confidence (
        pre_pct ,penetration ,has_gap ,vol_confirm ,
        )
        results .append (PatternResult (
        pattern_type =PatternType .EVENING_STAR ,
        start_idx =i -2 ,
        end_idx =i ,
        breakout_idx =i ,
        confidence =confidence ,
        notes =(
        f"prior advance {pre_pct :.1%}, penetration {penetration :.0%}, "
        f"{'gap [y]'if has_gap else 'no gap [!]'}, "
        f"{'volume up [y]'if vol_confirm else 'volume not up'}"
        ),
        ))

    return results 


def _calc_confidence (
pre_pct :float ,penetration :float ,
has_gap :bool ,vol_confirm :bool ,
)->float :
    score =0.0 
    score +=min (pre_pct /0.25 ,1.0 )*0.20 
    score +=min (penetration /0.80 ,1.0 )*0.25 # 深入越多越强
    score +=0.20 if has_gap else 0.05 # 跳空加分，无跳空降级
    score +=0.20 if vol_confirm else 0.0 
    score +=0.15 # 三根组合基础分
    return round (min (max (score ,0.0 ),1.0 ),2 )
