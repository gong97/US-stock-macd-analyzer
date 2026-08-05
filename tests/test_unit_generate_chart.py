import os
import tempfile

import pandas as pd

from us_macd_analyzer import (
    BuySignal,
    DivergenceResult,
    SellSignal,
    compute_indicators,
    generate_chart,
)


def test_generate_chart_creates_png(sample_ohlcv_df: pd.DataFrame) -> None:
    df = sample_ohlcv_df.copy()
    df.attrs["ticker"] = "TEST"
    compute_indicators(df)

    bullish = DivergenceResult(
        kind="bullish",
        price_idx_1=10,
        price_idx_2=20,
        macd_idx_1=10,
        macd_idx_2=20,
        price_val_1=float(df["close"].iloc[10]),
        price_val_2=float(df["close"].iloc[20]),
        macd_val_1=float(df["macd"].iloc[10]),
        macd_val_2=float(df["macd"].iloc[20]),
        source="dif",
    )

    buy_signal = BuySignal(
        ticker="TEST",
        divergence=bullish,
        prerequisites_met=True,
        trigger_type="ma_cross",
        trigger_idx=25,
        trigger_date=df.index[25].date().isoformat(),
        trigger_price=float(df["close"].iloc[25]),
    )

    sell_signals = [
        SellSignal(
            ticker="TEST",
            divergence=bullish,
            prerequisites_met=True,
            trigger_type="break_sma5",
            trigger_idx=35,
            trigger_date=df.index[35].date().isoformat(),
            trigger_price=float(df["close"].iloc[35]),
        )
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "chart.png")
        generate_chart(df, "TEST", bullish, None, buy_signal, sell_signals, output_path)

        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0
