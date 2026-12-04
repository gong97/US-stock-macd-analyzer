r"""US industry cycle table -- descriptive, not a test.

The A-share repo (Macd-Qlib-Analyzer) built an industry cycle table on Shenwan level-1
industries on 2026-12-02: scripts/industry_cycle_table.py (each year-end: rank industries by
the past 5 years, then what the winners / losers did over the next 1 and 3 years) and
scripts/industry_cycle_profile.py (per industry: relative-to-market cycles, current phase,
own-history analogues with a placebo). The user asked on 2026-12-03 for the same thing for US.

Data: Kenneth French's 30 industry portfolios (CRSP, SIC-based, reassigned every June, so the
membership is point-in-time and delisted stocks are included -- unlike our own qlib US data,
which starts in 2015 and only holds survivors). Monthly and daily, value- and equal-weighted,
from 1926-07. Published with a lag of one to two months.

Method, kept identical to the A-share scripts where the data allows:
- Market = all 30 industries combined, same weighting (value-weighted: firms x average size;
  equal-weighted: number of firms). Relative index = industry cumulative / market cumulative.
- Past 5 years = level[m-1] / level[m-61] - 1 (60-1 months, skipping the latest month).
- Year-end cohorts: rank the 30 industries by the past 5 years every December; losers / winners =
  bottom / top round(30 x 0.2) = 6. After 1 / 3 years = level[m+12] / level[m+36] / level[m] - 1;
  excess = industry - market. (The A-share table's member-percentile column has no equivalent:
  these are portfolio returns, not member returns.)
- Cycles: zigzag on the weekly relative index, a 20% reversal confirms a turn.
- Own-history analogues and their placebo (monthly relative returns shuffled 200 times).

Both weightings are computed; the page uses value-weighted (the user holds large caps / ETFs;
equal-weighted CRSP is dominated by micro caps). Everything is after the fact and nothing is
registered: clues only.

Usage:
    .venv\Scripts\python.exe scripts\us_industry_cycle.py            # xlsx + page JSONs
    .venv\Scripts\python.exe scripts\us_industry_cycle.py --refresh  # re-download French's files
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "cache" / "ff"
OUT = REPO / "cache" / "industry_cycle"
BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {"monthly": "30_Industry_Portfolios_CSV.zip", "daily": "30_Industry_Portfolios_daily_CSV.zip"}
MAX_AGE_DAYS = 7

GROUP = 0.2
FORM_M, H1, H3 = 60, 12, 36
ZIG = 0.20
PLACEBO_DRAWS, PLACEBO_SEED = 200, 20261203
ERAS = [(1926, 1962, "1931–1962"), (1963, 1999, "1963–1999"), (2000, 2100, "2000 至今")]

NAMES = {
    "Food": "食品", "Beer": "酒类", "Smoke": "烟草", "Games": "娱乐休闲", "Books": "出版印刷",
    "Hshld": "家庭用品", "Clths": "服装鞋帽", "Hlth": "医疗健康", "Chems": "化工", "Txtls": "纺织",
    "Cnstr": "建筑与建材", "Steel": "钢铁", "FabPr": "金属制品与机械", "ElcEq": "电气设备",
    "Autos": "汽车及零部件", "Carry": "航空航天与运输设备", "Mines": "采矿", "Coal": "煤炭",
    "Oil": "石油天然气", "Util": "公用事业", "Telcm": "电信", "Servs": "商业服务与软件",
    "BusEq": "计算机与半导体", "Paper": "造纸包装", "Trans": "交通运输", "Whlsl": "批发",
    "Rtail": "零售", "Meals": "餐饮酒店", "Fin": "金融", "Other": "其他",
}
# What the less obvious French industries hold (SIC ranges from French's Siccodes30 definitions).
NOTES = {
    "Servs": "SIC 73 等：软件、互联网、数据服务都在这里（如 MSFT、GOOGL、META）",
    "BusEq": "计算机、半导体、电子与通信设备（如 AAPL、NVDA）",
    "Rtail": "含网上零售（如 AMZN）",
    "Autos": "含 TSLA",
    "Fin": "银行、保险、券商、房地产与 REIT",
    "Hlth": "制药、医疗器械、医疗服务",
    "Other": "无法归类的公司",
}


# ---------------------------------------------------------------- data

def fetch(kind: str, refresh: bool) -> bytes:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / FILES[kind]
    stale = not path.is_file() or (time.time() - path.stat().st_mtime) > MAX_AGE_DAYS * 86400
    if refresh or stale:
        req = urllib.request.Request(BASE_URL + FILES[kind], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
        logger.info("downloaded %s (%.1f MB)", path.name, path.stat().st_size / 1e6)
    with zipfile.ZipFile(path) as z:
        return z.read(z.namelist()[0])


def sections(raw: bytes) -> tuple[dict[str, pd.DataFrame], str]:
    """French's CSVs are several tables stacked under title lines; split them by title."""
    text = raw.decode("latin-1")
    lines = text.splitlines()
    vintage = next((l.strip() for l in lines if "CRSP database" in l), "")
    out, i = {}, 0
    while i < len(lines):
        line = lines[i]
        if line.strip() and not line.startswith(",") and i + 1 < len(lines) and lines[i + 1].startswith(","):
            title = line.strip()
            header = [h.strip() for h in lines[i + 1].split(",")[1:]]
            j, rows = i + 2, []
            while j < len(lines) and lines[j].strip() and lines[j].lstrip()[0].isdigit():
                rows.append(lines[j].strip())
                j += 1
            if not rows:
                i = j
                continue
            df = pd.read_csv(io.StringIO("\n".join(rows)), header=None, index_col=0)
            df.columns = header
            out[title] = df.replace([-99.99, -999.0], np.nan)
            i = j
        else:
            i += 1
    return out, vintage


def load(refresh: bool) -> dict:
    m, vintage = sections(fetch("monthly", refresh))
    d, _ = sections(fetch("daily", refresh))

    def month_idx(df):
        df = df[df.index.astype(str).str.len() == 6].copy()
        df.index = pd.to_datetime(df.index.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
        return df.astype(float)

    def day_idx(df):
        df = df.copy()
        df.index = pd.to_datetime(df.index.astype(str), format="%Y%m%d")
        return df.astype(float)

    title = lambda tabs, key: next(k for k in tabs if key in k)  # noqa: E731
    data = {
        "vw_m": month_idx(m[title(m, "Value Weighted Returns -- Monthly")]) / 100,
        "ew_m": month_idx(m[title(m, "Equal Weighted Returns -- Monthly")]) / 100,
        "n_m": month_idx(m[title(m, "Number of Firms")]),
        "size_m": month_idx(m[title(m, "Average Firm Size")]),
        "vw_d": day_idx(d[title(d, "Value Weighted Returns -- Daily")]) / 100,
        "ew_d": day_idx(d[title(d, "Equal Weighted Returns -- Daily")]) / 100,
        "vintage": vintage,
    }
    logger.info("%s; monthly %s..%s, daily ..%s", vintage, data["vw_m"].index[0].date(),
                data["vw_m"].index[-1].date(), data["vw_d"].index[-1].date())
    return data


def weights(data: dict, w: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Market weights for each date: value = firms x average size, equal = firms (that month's)."""
    n, size = data["n_m"].clip(lower=0), data["size_m"]
    mw = (n * size) if w == "vw" else n
    month = index + pd.offsets.MonthEnd(0)
    return mw.reindex(month).set_axis(index)


def market(ret: pd.DataFrame, wt: pd.DataFrame) -> pd.Series:
    ok = ret.notna() & wt.notna() & (wt > 0)
    return (ret.where(ok, 0) * wt.where(ok, 0)).sum(1) / wt.where(ok, 0).sum(1)


def levels(data: dict, w: str) -> dict:
    rm, rd = data[f"{w}_m"], data[f"{w}_d"]
    mkt_m, mkt_d = market(rm, weights(data, w, rm.index)), market(rd, weights(data, w, rd.index))
    ind_m = (1 + rm.fillna(0)).cumprod().where(rm.notna().cummax())
    ind_d = (1 + rd.fillna(0)).cumprod().where(rd.notna().cummax())
    lm, ld = (1 + mkt_m).cumprod(), (1 + mkt_d).cumprod()
    return {"ind_m": ind_m, "mkt_m": lm, "rel_m": ind_m.div(lm, axis=0),
            "ind_d": ind_d, "rel_w": ind_d.div(ld, axis=0).resample("W-FRI").last()}


# ---------------------------------------------------------------- year-end cohorts

def cohorts(lv: dict) -> pd.DataFrame:
    ind, mkt = lv["ind_m"], lv["mkt_m"]
    months = ind.index
    rows = []
    ends = [i for i, T in enumerate(months) if T.month == 12]
    if months[-1].month != 12:
        ends.append(len(months) - 1)  # latest month: formation only
    for i in ends:
        if i - FORM_M - 1 < 0:
            continue
        T = months[i]
        past = (ind.iloc[i - 1] / ind.iloc[i - FORM_M - 1] - 1).dropna().sort_values()
        n = len(past)
        g = max(1, int(round(n * GROUP)))
        for rank, (code, r) in enumerate(past.items(), start=1):
            row = {"年底": T.strftime("%Y-%m"), "代码": code, "行业": NAMES.get(code, code), "过去5年涨跌": r,
                   "排名(1=跌最多)": rank, "行业数": n,
                   "分组": "输家" if rank <= g else "赢家" if rank > n - g else ""}
            for lab, H in (("1年", H1), ("3年", H3)):
                if i + 1 >= len(months):
                    continue
                j = min(i + H, len(months) - 1)
                row[f"之后{lab}收益"] = ind[code].iloc[j] / ind[code].iloc[i] - 1
                row[f"之后{lab}全市场"] = mkt.iloc[j] / mkt.iloc[i] - 1
                row[f"之后{lab}超额"] = row[f"之后{lab}收益"] - row[f"之后{lab}全市场"]
                row[f"之后{lab}截至"] = "" if i + H < len(months) else f"未满（到 {months[j]:%Y-%m}）"
            rows.append(row)
    return pd.DataFrame(rows)


def cohort_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for T, g in df.groupby("年底", sort=True):
        row = {"年底": T, "输家行业": "、".join(g[g["分组"] == "输家"]["行业"]),
               "赢家行业": "、".join(g[g["分组"] == "赢家"]["行业"])}
        for lab in ("1年", "3年"):
            col = f"之后{lab}收益"
            if col not in g or g[col].isna().all():
                continue
            lo, hi = g[g["分组"] == "输家"], g[g["分组"] == "赢家"]
            row[f"{lab}·输家平均"] = lo[col].mean()
            row[f"{lab}·赢家平均"] = hi[col].mean()
            row[f"{lab}·全市场"] = g[f"之后{lab}全市场"].iloc[0]
            row[f"{lab}·输家−赢家"] = row[f"{lab}·输家平均"] - row[f"{lab}·赢家平均"]
            row[f"{lab}·截至"] = g[f"之后{lab}截至"].iloc[0]
        out.append(row)
    return pd.DataFrame(out)


def era_summary(s: pd.DataFrame) -> pd.DataFrame:
    full = s[s["3年·截至"].fillna("") == ""].copy()
    full["y"] = full["年底"].str[:4].astype(int)
    rows = []
    for lo, hi, label in ERAS + [(0, 9999, "全部")]:
        e = full[(full["y"] >= lo) & (full["y"] <= hi)]
        if e.empty:
            continue
        rows.append({"时期": label, "批数": len(e),
                     "赢家之后3年跑赢市场的批数": int((e["3年·赢家平均"] > e["3年·全市场"]).sum()),
                     "输家之后3年跑赢市场的批数": int((e["3年·输家平均"] > e["3年·全市场"]).sum()),
                     "赢家之后3年平均超额": float((e["3年·赢家平均"] - e["3年·全市场"]).mean()),
                     "输家之后3年平均超额": float((e["3年·输家平均"] - e["3年·全市场"]).mean()),
                     "输家−赢家平均": float(e["3年·输家−赢家"].mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- per-industry profile
# zigzag / profile / _self_stats are the A-share repo's industry_cycle_profile.py, unchanged in logic.

def zigzag(s: pd.Series, thr: float) -> list[tuple[pd.Timestamp, float, str]]:
    """Confirmed turns (date, value, 'peak'/'trough'): a turn counts once price reverses by thr."""
    s = s.dropna()
    v, idx = s.to_numpy(), s.index
    pts, trend, hi, lo = [], 0, 0, 0
    for i in range(1, len(v)):
        if trend == 0:
            hi = i if v[i] > v[hi] else hi
            lo = i if v[i] < v[lo] else lo
            if v[i] >= v[lo] * (1 + thr):
                pts.append((lo, "trough")); trend, hi = 1, i
            elif v[i] <= v[hi] * (1 - thr):
                pts.append((hi, "peak")); trend, lo = -1, i
        elif trend == 1:
            if v[i] > v[hi]:
                hi = i
            elif v[i] <= v[hi] * (1 - thr):
                pts.append((hi, "peak")); trend, lo = -1, i
        else:
            if v[i] < v[lo]:
                lo = i
            elif v[i] >= v[lo] * (1 + thr):
                pts.append((lo, "trough")); trend, hi = 1, i
    return [(idx[i], float(v[i]), k) for i, k in pts if i > 0]


def months_between(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (b - a).days / 30.44


def profile(rel_w: pd.Series, rel_m: pd.Series, abs_d: pd.Series, name: str) -> tuple[dict, list]:
    pts = zigzag(rel_w, ZIG)
    up = [months_between(a[0], b[0]) for a, b in zip(pts, pts[1:]) if a[2] == "trough"]
    down = [months_between(a[0], b[0]) for a, b in zip(pts, pts[1:]) if a[2] == "peak"]
    amp_up = [b[1] / a[1] - 1 for a, b in zip(pts, pts[1:]) if a[2] == "trough"]
    amp_dn = [b[1] / a[1] - 1 for a, b in zip(pts, pts[1:]) if a[2] == "peak"]
    dur = np.array(up + down)
    cv = float(dur.std() / dur.mean()) if len(dur) >= 3 else float("nan")
    rw = rel_w.dropna()
    last_t, last_v, last_k = pts[-1] if pts else (rw.index[0], rw.iloc[0], "trough")
    since = months_between(last_t, rw.index[-1])
    move = rw.iloc[-1] / last_v - 1
    phase = "相对上行" if last_k == "trough" else "相对下行"
    typical = np.median(up) if last_k == "trough" and up else np.median(down) if down else float("nan")

    past = rel_m.shift(1) / rel_m.shift(FORM_M + 1) - 1
    f1 = rel_m.shift(-H1) / rel_m - 1
    f3 = rel_m.shift(-H3) / rel_m - 1
    hist = pd.DataFrame({"past": past, "f1": f1, "f3": f3}).dropna(subset=["past"])
    cur = float(hist["past"].iloc[-1])
    self_pct = float((hist["past"] <= cur).mean())
    q = pd.qcut(hist["past"], 5, labels=False, duplicates="drop")
    same = hist[q == q.iloc[-1]]
    same3, same1 = same.dropna(subset=["f3"]), same.dropna(subset=["f1"])
    episodes = int((same3.index.to_series().diff().dt.days.fillna(9999) > 366).sum())
    rc = hist.dropna(subset=["f3"])
    corr = float(rc["past"].corr(rc["f3"])) if len(rc) > 24 else float("nan")
    lo_b, hi_b = hist[q == 0].dropna(subset=["f3"]), hist[q == q.max()].dropna(subset=["f3"])
    ad = abs_d.dropna()
    row = {"行业": name,
           "过去5年相对全市场": cur, "自身历史分位(0=最低)": self_pct,
           "当前相对阶段": f"{phase}，自 {last_t:%Y-%m}（{since:.0f} 个月，{move:+.0%}）",
           "本阶段已走月数": since, "历史同向阶段中位月数": typical,
           "相对周期次数(完整上下行)": int(min(len(up), len(down))),
           "上行中位月数": float(np.median(up)) if up else float("nan"),
           "下行中位月数": float(np.median(down)) if down else float("nan"),
           "上行中位幅度": float(np.median(amp_up)) if amp_up else float("nan"),
           "下行中位幅度": float(np.median(amp_dn)) if amp_dn else float("nan"),
           "时长变异系数CV": cv,
           "同档历史之后1年相对": float(same1["f1"].mean()) if len(same1) else float("nan"),
           "同档历史之后3年相对": float(same3["f3"].mean()) if len(same3) else float("nan"),
           "同档历史之后3年跑赢比例": float((same3["f3"] > 0).mean()) if len(same3) else float("nan"),
           "同档出现段数": episodes,
           "自身最低档之后3年相对": float(lo_b["f3"].mean()) if len(lo_b) else float("nan"),
           "自身最高档之后3年相对": float(hi_b["f3"].mean()) if len(hi_b) else float("nan"),
           "过去5年→之后3年相关": corr,
           "绝对指数距历史最高": float(ad.iloc[-1] / ad.cummax().iloc[-1] - 1)}
    tps = [{"行业": name, "日期": t, "类型": "相对高点" if k == "peak" else "相对低点", "相对指数": v}
           for t, v, k in pts]
    return row, tps


def _self_stats(lv: pd.Series) -> tuple[float, float, float]:
    past = lv.shift(1) / lv.shift(FORM_M + 1) - 1
    f3 = lv.shift(-H3) / lv - 1
    h = pd.DataFrame({"p": past, "f": f3}).dropna(subset=["p"])
    q = pd.qcut(h["p"], 5, labels=False, duplicates="drop")
    hf = h.dropna(subset=["f"])
    qf = q[hf.index]
    return float(hf["p"].corr(hf["f"])), float(hf["f"][qf == 0].mean()), float(hf["f"][qf == qf.max()].mean())


def regularity(rel_m: pd.DataFrame, prof: pd.DataFrame) -> list[dict]:
    """Own-history analogues vs a placebo that shuffles each industry's monthly relative returns."""
    rng = np.random.default_rng(PLACEBO_SEED)
    cols = [rel_m[c].dropna() for c in rel_m.columns]
    obs = np.array([_self_stats(lv) for lv in cols])
    null = np.array([[_self_stats(pd.Series(np.exp(np.r_[0, np.cumsum(rng.permutation(np.log(lv).diff().dropna().to_numpy()))]),
                                            index=lv.index)) for lv in cols] for _ in range(PLACEBO_DRAWS)])
    reg = []
    for key, label, o, nl, lower in (
            ("corr", "过去 5 年相对与之后 3 年相对的相关（行业中位数）", np.nanmedian(obs[:, 0]), np.nanmedian(null[:, :, 0], 1), True),
            ("low3y", "处在自身最低五分之一之后 3 年相对（行业平均）", np.nanmean(obs[:, 1]), np.nanmean(null[:, :, 1], 1), False),
            ("high3y", "处在自身最高五分之一之后 3 年相对（行业平均）", np.nanmean(obs[:, 2]), np.nanmean(null[:, :, 2], 1), True),
            ("lowminushigh", "最低档 − 最高档", np.nanmean(obs[:, 1] - obs[:, 2]), np.nanmean(null[:, :, 1] - null[:, :, 2], 1), False)):
        reg.append({"key": key, "item": label, "observed": float(o), "random_median": float(np.median(nl)),
                    "random_lo": float(np.quantile(nl, .025)), "random_hi": float(np.quantile(nl, .975)),
                    "random_as_extreme": float(np.mean(nl <= o) if lower else np.mean(nl >= o))})
    # Same placebo inside each era. Over 100 years the full-sample result can come from volatility
    # clustering (shuffling spreads the 1930s swings evenly), so the era rows are the ones to read.
    for lo, hi, label in ERAS:
        sub = rel_m.loc[str(lo):str(hi)]
        cols = [sub[c].dropna() for c in sub.columns]
        cols = [lv for lv in cols if len(lv) > FORM_M + H3 + 24]
        obs = np.array([_self_stats(lv) for lv in cols])
        null = np.array([[_self_stats(pd.Series(np.exp(np.r_[0, np.cumsum(rng.permutation(np.log(lv).diff().dropna().to_numpy()))]),
                                                index=lv.index)) for lv in cols] for _ in range(PLACEBO_DRAWS)])
        for key, label2, o, nl, lower in (
                ("corr", "相关（行业中位数）", np.nanmedian(obs[:, 0]), np.nanmedian(null[:, :, 0], 1), True),
                ("lowminushigh", "最低档 − 最高档", np.nanmean(obs[:, 1] - obs[:, 2]), np.nanmean(null[:, :, 1] - null[:, :, 2], 1), False)):
            reg.append({"key": f"{key}_{lo}", "item": f"只用 {label}：{label2}", "observed": float(o),
                        "random_median": float(np.median(nl)), "random_lo": float(np.quantile(nl, .025)),
                        "random_hi": float(np.quantile(nl, .975)),
                        "random_as_extreme": float(np.mean(nl <= o) if lower else np.mean(nl >= o))})
    cv = prof["时长变异系数CV"]
    stable = int(((cv < 0.4) & (prof["相对周期次数(完整上下行)"] >= 3)).sum())
    reg += [{"key": "cv_median", "item": "周期时长变异系数（行业中位数，< 0.4 才算稳定）", "observed": float(cv.median())},
            {"key": "stable_count", "item": "时长稳定且至少 3 个完整周期的行业数", "observed": float(stable)},
            {"key": "industries", "item": "行业数", "observed": float(len(prof))}]
    return reg


def clue(row: dict, rank: int, n: int, eras: pd.DataFrame) -> str:
    g = max(1, round(n * GROUP))
    allr = eras[eras["时期"] == "全部"].iloc[0]
    new = eras[eras["时期"] == ERAS[-1][2]].iloc[0]

    def hist(side: str) -> str:
        return (f"历史上这一组之后 3 年：全部 {int(allr['批数'])} 批里 {int(allr[f'{side}之后3年跑赢市场的批数'])} 批跑赢市场、"
                f"平均超额 {allr[f'{side}之后3年平均超额']:+.1%}；2000 年以来 {int(new['批数'])} 批里 "
                f"{int(new[f'{side}之后3年跑赢市场的批数'])} 批、平均 {new[f'{side}之后3年平均超额']:+.1%}")

    parts = []
    if rank > n - g:
        parts.append("5 年涨幅居前：" + hist("赢家"))
    elif rank <= g:
        parts.append("5 年跌幅居前：" + hist("输家"))
    cv = row["时长变异系数CV"]
    if np.isfinite(cv) and cv < 0.4 and row["相对周期次数(完整上下行)"] >= 3:
        parts.append(f"周期时长较稳（上行约 {row['上行中位月数']:.0f} 月、下行约 {row['下行中位月数']:.0f} 月）")
    else:
        parts.append("周期时长不规律")
    return "；".join(parts)


# ---------------------------------------------------------------- build + output

def build(data: dict, w: str) -> dict:
    lv = levels(data, w)
    rel_m, rel_w = lv["rel_m"], lv["rel_w"]
    rows, tps = [], []
    for code in rel_m.columns:
        name = NAMES.get(code, code)
        r, t = profile(rel_w[code], rel_m[code], lv["ind_d"][code], name)
        r["代码"], r["数据说明"] = code, NOTES.get(code, "")
        rows.append(r)
        tps += [{**x, "代码": code} for x in t]
    prof = pd.DataFrame(rows).sort_values("过去5年相对全市场").reset_index(drop=True)
    prof.insert(1, "横截面排名(1=跌最多)", range(1, len(prof) + 1))
    ct = cohorts(lv)
    cs = cohort_summary(ct)
    eras = era_summary(cs)
    prof["线索"] = [clue(r, int(r["横截面排名(1=跌最多)"]), len(prof), eras) for r in prof.to_dict("records")]
    reg = regularity(rel_m, prof)
    return {"lv": lv, "prof": prof, "tps": pd.DataFrame(tps), "ct": ct, "cs": cs, "eras": eras, "reg": reg}


def write_xlsx(res: dict, other: dict, path: Path, vintage: str) -> None:
    from openpyxl.styles import Alignment, Font

    analog_cols = ["同档历史之后1年相对", "同档历史之后3年相对", "同档历史之后3年跑赢比例", "同档出现段数",
                   "自身最低档之后3年相对", "自身最高档之后3年相对", "过去5年→之后3年相关"]
    prof = res["prof"]
    reg = pd.DataFrame(res["reg"])
    ew_eras = other["eras"].copy()
    ew_eras.insert(0, "加权", "等权（对照）")
    vw_eras = res["eras"].copy()
    vw_eras.insert(0, "加权", "市值加权")
    ew_reg = pd.DataFrame(other["reg"])[["item", "observed"]].rename(columns={"observed": "等权（对照）"})
    reg = reg.merge(ew_reg, on="item", how="left")
    rel_m = res["lv"]["rel_m"].rename(columns=NAMES)
    notes = pd.DataFrame({"说明": [l for l in __doc__.split("\n") if l.strip()][:30] + [f"数据：{vintage}"]})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        prof.drop(columns=analog_cols).to_excel(xw, sheet_name="逐行业周期表", index=False)
        pd.concat([vw_eras, ew_eras]).to_excel(xw, sheet_name="赢家输家分时期", index=False)
        reg.to_excel(xw, sheet_name="有没有规律", index=False)
        res["cs"].to_excel(xw, sheet_name="每年输家vs赢家", index=False)
        res["ct"].to_excel(xw, sheet_name="明细", index=False)
        res["tps"].to_excel(xw, sheet_name="相对转折点", index=False)
        prof[["行业", "自身历史分位(0=最低)"] + analog_cols].to_excel(xw, sheet_name="自身类比（看安慰剂）", index=False)
        rel_m.apply(lambda s: s / s.dropna().iloc[0]).round(4).to_excel(xw, sheet_name="月度相对指数")
        notes.to_excel(xw, sheet_name="说明", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            header = [str(c.value or "") for c in ws[1]]
            for row in ws.iter_rows(min_row=2):
                for j, cell in enumerate(row):
                    if not isinstance(cell.value, float):
                        continue
                    h = header[j]
                    if "相关" in h or "CV" in h or h in ("observed", "random_median", "random_lo", "random_hi", "等权（对照）"):
                        cell.number_format = "0.000"
                    elif "月" in h and "相对" not in h:
                        cell.number_format = "0"
                    elif any(k in h for k in ("比例", "分位")):
                        cell.number_format = "0%"
                    else:
                        cell.number_format = "+0.0%;-0.0%;0.0%"
            ws.column_dimensions["A"].width = 18
            if ws.title == "说明":
                ws.column_dimensions["A"].width = 130
            if ws.title == "有没有规律":
                ws.column_dimensions["B"].width = 60
            if ws.title == "每年输家vs赢家":
                for col in ("B", "C"):
                    ws.column_dimensions[col].width = 60


def clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v


def dump(path: Path, rows: list[dict], meta: list[dict]) -> None:
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    path.write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    logger.info("wrote %s (%d rows, %.0f KB)", path.name, len(rows), path.stat().st_size / 1024)


def export(res: dict, out: Path, vintage: str) -> None:
    """Page JSONs in the same shape as the A-share page's (profile / relidx / turns / regularity / cohorts)."""
    code_meta = [{"label": "us_industry_cycle.py", "value": Path(__file__).read_text(encoding="utf-8"),
                  "type": "code", "lang": "python"}]
    lv, prof = res["lv"], res["prof"]
    rel_w, rel_m = lv["rel_w"], lv["rel_m"]
    base = {k: float(rel_m[k].dropna().iloc[0]) for k in rel_m.columns}
    data_end = lv["ind_d"].index[-1].strftime("%Y-%m-%d")
    meta_end = [{"label": "数据截至", "value": data_end}, {"label": "数据来源", "value": vintage + "；Kenneth French 30 行业组合，市值加权"}]
    n = len(prof)
    g = max(1, round(n * GROUP))
    tps = res["tps"]
    turns = [{"industry": r["行业"], "date": r["日期"].strftime("%Y-%m-%d"),
              "type": "peak" if r["类型"] == "相对高点" else "trough", "rel": r["相对指数"] / base[r["代码"]]}
             for r in tps.to_dict("records")]
    rows = []
    for i, r in enumerate(prof.to_dict("records"), start=1):
        last = max((t for t in turns if t["industry"] == r["行业"]), key=lambda t: t["date"], default=None)
        rows.append({
            "rank": i, "industry": r["行业"], "code": r["代码"], "rel5y": r["过去5年相对全市场"],
            "self_pct": r["自身历史分位(0=最低)"],
            "group": "5 年赢家" if i > n - g else "5 年输家" if i <= g else "中间",
            "phase": "相对上行" if (last is None or last["type"] == "trough") else "相对下行",
            "phase_since": last["date"][:7] if last else None, "phase_months": r["本阶段已走月数"],
            "phase_move": float(rel_w[r["代码"]].dropna().iloc[-1] / (last["rel"] * base[r["代码"]]) - 1) if last else None,
            "typical_months": r["历史同向阶段中位月数"], "cycles": r["相对周期次数(完整上下行)"],
            "up_months": r["上行中位月数"], "down_months": r["下行中位月数"],
            "up_amp": r["上行中位幅度"], "down_amp": r["下行中位幅度"], "cv": r["时长变异系数CV"],
            "from_high": r["绝对指数距历史最高"], "data_note": r["数据说明"], "clue": r["线索"]})
    dump(out / "profile.json", rows, code_meta + meta_end)

    rel_rows = []
    for code in rel_m.columns:
        s = (rel_m[code] / base[code]).dropna()
        rel_rows += [{"month": d.strftime("%Y-%m"), "industry": NAMES[code], "rel": float(v)} for d, v in s.items()]
    dump(out / "relidx.json", rel_rows, code_meta + [{"label": "口径", "value": "行业市值加权累计 ÷ 全市场市值加权累计，月末，以 1926-07 为 1"}])
    dump(out / "turns.json", turns, code_meta + [{"label": "口径", "value": f"周线相对指数 zigzag，反向走出 {ZIG:.0%} 才确认"}])
    dump(out / "regularity.json", res["reg"], code_meta + [
        {"label": "安慰剂", "value": f"每个行业的月度相对收益随机打乱顺序 {PLACEBO_DRAWS} 次（种子 {PLACEBO_SEED}），同样算一遍"}])
    coh = [{"year": r["年底"][:4], "losers": r["输家行业"], "winners": r["赢家行业"],
            "loser_3y": r["3年·输家平均"], "winner_3y": r["3年·赢家平均"], "market_3y": r["3年·全市场"],
            "full": not isinstance(r.get("3年·截至"), str) or r["3年·截至"] == ""}
           for r in res["cs"].to_dict("records") if pd.notna(r.get("3年·输家平均"))]
    dump(out / "cohorts.json", coh, code_meta)
    dump(out / "eras.json", res["eras"].rename(columns={
        "时期": "era", "批数": "n", "赢家之后3年跑赢市场的批数": "winner_beat", "输家之后3年跑赢市场的批数": "loser_beat",
        "赢家之后3年平均超额": "winner_excess", "输家之后3年平均超额": "loser_excess", "输家−赢家平均": "loser_minus_winner",
    }).to_dict("records"), code_meta)


logger = logging.getLogger("us_industry_cycle")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refresh", action="store_true", help="re-download French's files even if cached")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    data = load(args.refresh)
    vw, ew = build(data, "vw"), build(data, "ew")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_xlsx(vw, ew, out / "us_industry_cycle.xlsx", data["vintage"])
    page = out / "page"
    page.mkdir(exist_ok=True)
    export(vw, page, data["vintage"])
    pd.set_option("display.width", 200)
    for lab, r in (("市值加权", vw), ("等权", ew)):
        print(f"\n== {lab} ==")
        print(r["eras"].to_string(index=False))
        print(pd.DataFrame(r["reg"])[["item", "observed"] + [c for c in ("random_median", "random_as_extreme")
                                                             if c in pd.DataFrame(r["reg"])]].to_string(index=False))
    print("\n现在（市值加权）：")
    print(vw["prof"][["行业", "过去5年相对全市场", "自身历史分位(0=最低)", "当前相对阶段", "时长变异系数CV"]].to_string(index=False))
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
