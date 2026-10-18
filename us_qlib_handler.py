"""Alpha158 extended with SEPA / VCP / volume / relative-to-market features.

Ported from the A-share analyzer's custom_qlib_handler.py. The feature
expressions are pure OHLCV geometry and carry over unchanged; what differs is
the benchmark (SPY rather than CSI 300) and the absence of the entry-gap
column, which existed only to detect A-share limit-up bars that cannot
actually be bought. US markets have no daily price limits, so that entire
mechanism is gone along with its processors.

All features use current and past data only. A negative Ref -- Ref($close, -1)
-- reaches into the future and would leak the answer into the inputs; the only
place negative Ref is legitimate is the label.
"""

from __future__ import annotations

import logging
import os

from qlib.contrib.data.handler import Alpha158

logger = logging.getLogger(__name__)

# Bump this whenever the feature set changes. Two training runs with different
# feature sets are not comparable, and without a version stamp in the metrics
# file there is no way to tell afterwards whether a metric moved because of a
# feature change or something else.
FEATURE_SET_VERSION = "us_alpha158_sepa_vcp_idxbeta_v1"

# Benchmark for the relative-to-market features. Must exist in the Qlib binary
# store: ChangeInstrument resolves against the store, and a missing symbol
# yields NaN silently rather than raising. us_qlib_data.py downloads it.
BENCHMARK = "SPY"


def _benchmark_return(symbol: str = BENCHMARK) -> str:
    """Daily return of the benchmark, as a Qlib expression fragment."""
    close = f'ChangeInstrument("{symbol}",$close)'
    return f"{close}/Ref({close},1)-1"


_BENCH_RET = _benchmark_return()
_STOCK_RET = "$close/Ref($close,1)-1"

# Beta over 60 sessions, written as Cov/Var rather than with Corr().
# qlib 0.9.7's Corr() raises a broadcast error across instruments when the two
# series have different lengths, which is the normal case here.
_BETA60 = f"Cov({_STOCK_RET},{_BENCH_RET},60)/(Var({_BENCH_RET},60)+1e-12)"


def _benchmark_momentum(window: int, symbol: str = BENCHMARK) -> str:
    """Cumulative benchmark return over *window* sessions."""
    close = f'ChangeInstrument("{symbol}",$close)'
    return f"{close}/(Ref({close},{window})+1e-12)-1"


def _residual_momentum(window: int) -> str:
    """Momentum with the market-explained portion removed.

    stock return - beta * market return, over the same window.

    In a large-cap universe most of a stock's move is the market's move, so
    raw momentum largely ranks stocks by beta -- and in a rising market every
    high-beta name looks strong, which is not stock selection. Stripping the
    market component leaves what the company did on its own.

    Measured on this dataset (S&P 500, 2024-2026, 312k rows): raw 60-day
    momentum scores Rank IC +0.0098, the residual version +0.0201.
    """
    raw = f"$close/(Ref($close,{window})+1e-12)-1"
    return f"({raw})-({_BETA60})*({_benchmark_momentum(window)})"


EXTRA_FEATURES: list[tuple[str, str]] = [
    # ─────────────────────────────────────────────────────────────
    # SEPA / long-term trend template
    # ─────────────────────────────────────────────────────────────
    ("$close/(Mean($close,50)+1e-12)-1", "SEPA_CLOSE_MA50"),
    ("$close/(Mean($close,150)+1e-12)-1", "SEPA_CLOSE_MA150"),
    ("$close/(Mean($close,200)+1e-12)-1", "SEPA_CLOSE_MA200"),
    ("Mean($close,50)/(Mean($close,150)+1e-12)-1", "SEPA_MA50_MA150"),
    ("Mean($close,150)/(Mean($close,200)+1e-12)-1", "SEPA_MA150_MA200"),
    ("Mean($close,200)/(Ref(Mean($close,200),20)+1e-12)-1", "SEPA_MA200_SLOPE20"),

    # Distance to the 52-week high; closer to 0 means nearer the high.
    ("$close/(Max($high,250)+1e-12)-1", "SEPA_DIST_HIGH250"),
    # Advance off the 52-week low.
    ("$close/(Min($low,250)+1e-12)-1", "SEPA_ABOVE_LOW250"),
    # Where in the last 250 sessions the high occurred.
    ("IdxMax($high,250)/250", "SEPA_DAYS_HIGH250"),
    # Breakout against the 250-day high as of yesterday: Ref(...,1) keeps
    # today's own high out of the denominator.
    ("$close/(Ref(Max($high,250),1)+1e-12)-1", "SEPA_BREAKOUT250"),

    # Medium and long-term momentum
    ("$close/(Ref($close,60)+1e-12)-1", "SEPA_MOM60"),
    ("$close/(Ref($close,120)+1e-12)-1", "SEPA_MOM120"),
    ("$close/(Ref($close,250)+1e-12)-1", "SEPA_MOM250"),

    # ─────────────────────────────────────────────────────────────
    # VCP / volatility contraction
    # ─────────────────────────────────────────────────────────────
    # Below 1 means recent volatility is contracting against its own baseline.
    (
        "Std($close/Ref($close,1)-1,10)/(Std($close/Ref($close,1)-1,40)+1e-12)",
        "VCP_RETSTD10_40",
    ),
    (
        "Mean(($high-$low)/($close+1e-12),10)"
        "/(Mean(($high-$low)/($close+1e-12),40)+1e-12)",
        "VCP_RANGE10_40",
    ),
    (
        "(Max($high,10)-Min($low,10))/(Max($high,40)-Min($low,40)+1e-12)",
        "VCP_WIDTH10_40",
    ),

    # Drawdown from recent highs
    ("$close/(Max($high,10)+1e-12)-1", "VCP_DRAWDOWN10"),
    ("$close/(Max($high,20)+1e-12)-1", "VCP_DRAWDOWN20"),
    ("$close/(Max($high,60)+1e-12)-1", "VCP_DRAWDOWN60"),

    # Positive means recent lows are rising.
    ("Min($low,10)/(Min($low,30)+1e-12)-1", "VCP_HIGHER_LOW10_30"),

    # ─────────────────────────────────────────────────────────────
    # Volume behaviour
    # ─────────────────────────────────────────────────────────────
    ("Mean($volume,5)/(Mean($volume,20)+1e-12)", "VOL_RATIO5_20"),
    ("Mean($volume,10)/(Mean($volume,50)+1e-12)", "VOL_RATIO10_50"),
    ("$volume/(Mean($volume,50)+1e-12)", "VOL_CURRENT_50"),
    (
        "Sum($volume*($close>Ref($close,1)),20)/(Sum($volume,20)+1e-12)",
        "VOL_UP_SHARE20",
    ),
    (
        "Sum($volume*($close<Ref($close,1)),20)/(Sum($volume,20)+1e-12)",
        "VOL_DOWN_SHARE20",
    ),
    (
        "(Sum($volume*($close>Ref($close,1)),20)"
        "-Sum($volume*($close<Ref($close,1)),20))/(Sum($volume,20)+1e-12)",
        "VOL_ACCUM_DIST20",
    ),

    # ─────────────────────────────────────────────────────────────
    # Risk and execution
    # ─────────────────────────────────────────────────────────────
    # ATR20 relative to price.
    (
        "Mean(Greater($high-$low,Greater(Abs($high-Ref($close,1)),"
        "Abs($low-Ref($close,1)))),20)/($close+1e-12)",
        "RISK_ATR20",
    ),
    # Opening gap against the prior close.
    ("$open/(Ref($close,1)+1e-12)-1", "RISK_GAP1"),

    # ─────────────────────────────────────────────────────────────
    # Relative to the market
    # ─────────────────────────────────────────────────────────────
    #
    # A counterintuitive point worth stating: features of the form
    # "stock return minus index return" are useless here. The label goes
    # through CSRankNorm, so the model solves a daily cross-sectional ranking
    # problem, and the index return is the same scalar for every stock on a
    # given day. Subtracting a shared constant cannot reorder anything.
    #
    # What does help are stock-specific quantities. Beta and residual
    # volatility differ across names on the same day, so they can reorder.
    # Measured on the A-share equivalent: an excess-return feature had a
    # daily rank correlation of +1.0000 with plain momentum (fully redundant),
    # while beta came in at +0.05 (nearly orthogonal) and residual volatility
    # at +0.33 (adds something).
    ("$close/(Ref($close,1)+1e-12)-1", "STOCK_RET1"),
    (_BETA60, "IDX_BETA60"),

    # Residual volatility: what is left of a stock's movement once the part
    # the benchmark explains is removed. Unlike plain Std, the market factor
    # has already been stripped out.
    (
        f"Std({_STOCK_RET}-({_BETA60})*({_BENCH_RET}),60)",
        "IDX_RESIDSTD60",
    ),
]


# Labels beyond this magnitude are treated as data errors, not returns.
#
# A 10-session forward return of +200% is possible but vanishingly rare; the
# first broad-universe build produced one of +130,638%, from a penny stock
# whose reverse split yfinance applied retroactively to the entry price but
# not the exit. Under MSE that single row carries the weight of a million
# ordinary ones, so the model optimises for reproducing corrupt data.
#
# The A-share pipeline has the same guard as ANOMALY_MULTIPLE. It was dropped
# during the port as limit-up machinery, which was a misreading: price limits
# are China-specific, but bad split adjustment is universal.
MAX_ABS_LABEL = 2.0


class MaskExtremeLabel:
    """Blank out labels whose magnitude marks them as corrupt.

    Set to NaN rather than clipped: a clipped +200% is still a strong buy
    signal the model will chase, whereas NaN removes the row via DropnaLabel.
    An unexplained extreme is not information, so it should not vote.

    Must run before DropnaLabel in learn_processors, or the NaNs it writes
    survive into training.
    """

    def __init__(self, max_abs: float = MAX_ABS_LABEL, fields_group: str = "label"):
        self.max_abs = float(max_abs)
        self.fields_group = fields_group

    def fit(self, df=None):
        pass

    def is_for_infer(self) -> bool:
        # Inference has no label to mask, and returning True would make Qlib
        # apply this to the prediction path where it makes no sense.
        return False

    def readonly(self) -> bool:
        return False

    def __call__(self, df):
        from qlib.data.dataset.processor import get_group_columns

        columns = get_group_columns(df, self.fields_group)
        if columns is None or len(columns) == 0:
            return df

        subset = df[columns]
        extreme = subset.abs() > self.max_abs
        count = int(extreme.to_numpy().sum())

        if count:
            logger.warning(
                "masked %d label(s) beyond +/-%.0f%% as data errors",
                count,
                self.max_abs * 100,
            )
            df[columns] = subset.mask(extreme)

        return df


# ── Experimental transforms: measured, did not help, off by default ───────────
#
# Residual momentum and industry-relative normalization are well documented
# (Blitz/Huij/Martens 2011; Asness/Porter/Stevens) and tested strongly as
# standalone features on this data -- 60-day momentum improves from Rank IC
# +0.0098 raw to +0.0201 residualized, +0.0205 industry-relative, and +0.0272
# with both.
#
# Added to the full Alpha158 model they made it worse: broad-trained,
# S&P 500-scored test Rank IC went from +0.0291 to -0.0091.
#
# The likely reason is that the information is already present. Residual and
# raw momentum correlate at 0.91, and Alpha158 already carries 158 features
# including beta and volatility measures. A standalone Rank IC answers "how
# much does this feature know versus nothing", not "how much does it add to
# 158 existing features" -- and the second number is what matters here. The
# eleven extra columns also widen the overfitting surface without adding a
# single row of training data.
#
# Kept because both are cheap to re-enable and may behave differently on the
# broad universe, where the signal is real (walk-forward t=5.69). Enable with
# US_QLIB_EXTRA_TRANSFORMS=1, then re-run the walk-forward before trusting it.
# See docs/ml-findings.md.
ENABLE_EXTRA_TRANSFORMS = os.environ.get(
    "US_QLIB_EXTRA_TRANSFORMS", ""
).strip().lower() in {"1", "true", "yes", "on"}

if ENABLE_EXTRA_TRANSFORMS:
    EXTRA_FEATURES.extend([
        (_residual_momentum(60), "RESID_MOM60"),
        (_residual_momentum(120), "RESID_MOM120"),
        (_residual_momentum(250), "RESID_MOM250"),
    ])
    logger.info("experimental transforms enabled: residual momentum added")


# Features that get an industry-relative twin. Momentum and trend-position
# measures are the ones that confound "the sector moved" with "this company
# outperformed"; volume ratios and volatility are already self-relative.
INDUSTRY_RELATIVE_FEATURES = (
    "SEPA_MOM60",
    "SEPA_MOM120",
    "SEPA_MOM250",
    # Present only when US_QLIB_EXTRA_TRANSFORMS is set. Listing them
    # unconditionally is harmless: the processor skips names it does not find.
    "RESID_MOM60",
    "RESID_MOM120",
    "RESID_MOM250",
    "SEPA_DIST_HIGH250",
    "SEPA_CLOSE_MA200",
)


class IndustryRelative:
    """Add a within-sector demeaned twin of selected features.

    Splits each characteristic into its within-industry and across-industry
    components (Asness, Porter & Stevens). Both are priced, but the
    within-industry version is estimated more precisely: a semiconductor up
    18% while semis are up 15% has outperformed by 3%, not 18%.

    This cannot be a Qlib expression -- expressions evaluate per instrument,
    and demeaning needs every name on a given day at once. Hence a processor.

    Measured on this dataset (S&P 500, 2024-2026): 60-day momentum improves
    from Rank IC +0.0098 to +0.0205 industry-relative, and residual momentum
    from +0.0201 to +0.0272 when both transforms are applied.

    Runs on both the learn and infer paths: unlike a label mask, this is a
    feature transform and the model needs it at prediction time too.
    """

    def __init__(self, features: tuple[str, ...] = INDUSTRY_RELATIVE_FEATURES,
                 suffix: str = "_IND"):
        self.features = tuple(features)
        self.suffix = suffix
        self._sectors: dict[str, str] | None = None

    def fit(self, df=None):
        pass

    def is_for_infer(self) -> bool:
        return True

    def readonly(self) -> bool:
        return False

    def _sector_map(self) -> dict[str, str]:
        if self._sectors is None:
            from us_sectors import get_sector_map

            self._sectors = get_sector_map()
        return self._sectors

    def __call__(self, df):
        import pandas as pd

        sectors = self._sector_map()
        if not sectors:
            logger.warning(
                "no sector map available; industry-relative features skipped"
            )
            return df

        instruments = df.index.get_level_values("instrument")
        sector_series = pd.Series(
            [sectors.get(str(i).upper()) for i in instruments], index=df.index
        )

        # Names outside the sector map are left alone rather than pooled: a
        # bucket of unrelated companies has no meaningful mean to subtract.
        known = sector_series.notna()
        if not known.any():
            logger.warning("no instruments matched the sector map")
            return df

        dates = df.index.get_level_values("datetime")
        groups = [dates, sector_series]

        added = 0
        for column in df.columns:
            # Column names are ("feature", "NAME") tuples under a MultiIndex.
            name = column[1] if isinstance(column, tuple) else column
            if name not in self.features:
                continue

            values = df[column]
            sector_mean = values.groupby(groups).transform("mean")

            new_name = (
                (column[0], f"{name}{self.suffix}")
                if isinstance(column, tuple)
                else f"{name}{self.suffix}"
            )
            # Unmatched rows keep the raw value: subtracting nothing is the
            # correct no-op, whereas NaN would drop the row downstream.
            df[new_name] = (values - sector_mean).where(known, values)
            added += 1

        if added:
            logger.info(
                "industry-relative: added %d feature(s) across %d sectors",
                added, sector_series[known].nunique(),
            )

        return df


# ---------------------------------------------------------------------------
# Interest-rate exposure (scripts/rate_beta_us.py): off unless US_QLIB_MACRO_BETAS names keys
# ---------------------------------------------------------------------------
#
# A rate level is one number per day for every stock and cannot change a cross-sectional ranking, so
# only a stock's exposure to rate changes is a candidate: the 60-session beta of its daily return to the
# daily change in a Treasury yield, lagged one session (H.15 yields for day t appear the next afternoon).
# The series are not price data: scripts/rate_beta_us.py --store writes them into the qlib store as
# pseudo-instruments (field $chg), read here with ChangeInstrument like SPY above. A missing
# pseudo-instrument gives a silent all-NaN column, so the daily pipeline must never enable this without
# a fetch and a staleness guard.
#
# Tested 2026-10-18 (scripts/rate_beta_us.py, ledger rate2y-beta-us / rate10y-beta-us): not effective.
# Orthogonal to the existing features (max mean daily Spearman +0.27, IDX_BETA60), but over a placebo
# column (same expression on permuted 2-year changes) the broad_pit Rank IC moved +0.0038 (2y, t 1.49)
# and +0.0050 (10y, t 1.50), 5/9 windows each, against Holm 1.96 / 2.24 and 6/9. Nothing on the S&P 500.
# The two deltas correlate +0.88 per window, as the A-share macro betas did. Off; the line is closed.
MACRO_FIELD = "chg"
MACRO_INSTRUMENTS = {"d2y": "macro_d2y", "d10y": "macro_d10y", "placebo": "macro_placebo"}
MACRO_NAMES = {"d2y": "RATE2Y_BETA60", "d10y": "RATE10Y_BETA60", "placebo": "PLACEBO_BETA60"}


def macro_beta_expression(key: str) -> str:
    factor = f'ChangeInstrument("{MACRO_INSTRUMENTS[key]}",${MACRO_FIELD})'
    return f"Ref(Cov({_STOCK_RET},{factor},60)/(Var({factor},60)+1e-12),1)"


def enabled_macro_betas() -> list[str]:
    raw = os.environ.get("US_QLIB_MACRO_BETAS", "")
    keys = [k.strip().lower() for k in raw.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MACRO_INSTRUMENTS]
    if unknown:
        raise ValueError(f"US_QLIB_MACRO_BETAS: unknown key(s) {unknown}; known {sorted(MACRO_INSTRUMENTS)}")
    return keys


class Alpha158US(Alpha158):
    """Alpha158 plus the SEPA / VCP / volume / market-relative feature block.

    label_mode:
        return          entry at next open, exit at close H sessions later
        risk_adjusted   the same return, penalised by peak drawdown
        breakout_binary 1 when the target is reached and drawdown stays capped
    """

    def __init__(
        self,
        *args,
        label_horizon: int = 10,
        label_mode: str = "return",
        drawdown_penalty: float = 0.5,
        breakout_target: float = 0.10,
        stop_limit: float = 0.06,
        **kwargs,
    ):
        # A one-session horizon would make entry and exit the same bar.
        if label_horizon < 2:
            raise ValueError("label_horizon must be at least 2")

        self.label_horizon = int(label_horizon)
        self.label_mode = label_mode
        self.drawdown_penalty = float(drawdown_penalty)
        self.breakout_target = float(breakout_target)
        self.stop_limit = float(stop_limit)

        super().__init__(*args, **kwargs)

    def get_feature_config(self):
        base_fields, base_names = super().get_feature_config()
        extra_fields = [expression for expression, _ in EXTRA_FEATURES]
        extra_names = [name for _, name in EXTRA_FEATURES]
        for key in enabled_macro_betas():
            extra_fields.append(macro_beta_expression(key))
            extra_names.append(MACRO_NAMES[key])
        return [*base_fields, *extra_fields], [*base_names, *extra_names]

    def get_label_config(self):
        h = self.label_horizon

        # The signal is produced after the close, so the earliest realistic
        # entry is the next open -- not that day's close, which is already
        # gone by the time the signal exists.
        entry = "Ref($open,-1)"

        future_close = f"Ref($close,-{h})"
        future_high = f"Ref(Max($high,{h}),-{h})"
        future_low = f"Ref(Min($low,{h}),-{h})"

        future_return = f"({future_close}/({entry}+1e-12)-1)"
        max_upside = f"({future_high}/({entry}+1e-12)-1)"

        # This is a paper drawdown, not an achievable stop price: it assumes
        # the position could be exited at future_low, ignoring gaps and
        # liquidity. risk_adjusted and breakout_binary therefore understate
        # tail risk. The default label_mode is "return", which has no drawdown
        # term and is unaffected.
        max_drawdown = f"Greater(1-{future_low}/({entry}+1e-12),0)"

        if self.label_mode == "return":
            expression = future_return
            name = f"RET{h}_NEXT_OPEN"

        elif self.label_mode == "risk_adjusted":
            expression = f"({future_return})-{self.drawdown_penalty}*({max_drawdown})"
            name = f"RISK_ADJ_RET{h}"

        elif self.label_mode == "breakout_binary":
            # An approximation: it cannot tell whether the stop or the target
            # was hit first, only that both conditions held over the window.
            condition = (
                f"(({max_upside})>{self.breakout_target})"
                f"&(({max_drawdown})<{self.stop_limit})"
            )
            expression = f"If({condition},1,0)"
            name = f"BREAKOUT{h}"

        else:
            raise ValueError(f"Unsupported label_mode: {self.label_mode}")

        return [expression], [name]
