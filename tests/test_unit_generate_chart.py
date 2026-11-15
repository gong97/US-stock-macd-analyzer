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


def test_generate_chart_runs_from_several_threads_at_once(sample_ohlcv_df: pd.DataFrame, tmp_path) -> None:
    """ThreadingHTTPServer charts concurrently; with pyplot's global current figure that saved the wrong one."""
    import threading

    import matplotlib.image as mpimg

    df = sample_ohlcv_df.copy()
    compute_indicators(df)
    errors: list[BaseException] = []

    def work(ticker: str) -> None:
        try:
            frame = df.copy()
            frame.attrs["ticker"] = ticker
            generate_chart(frame, ticker, None, None, None, [], str(tmp_path / f"{ticker}.png"))
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion below
            errors.append(exc)

    tickers = [f"T{i}" for i in range(6)]
    threads = [threading.Thread(target=work, args=(t,)) for t in tickers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors
    shapes = {mpimg.imread(tmp_path / f"{t}.png").shape for t in tickers}
    assert len(shapes) == 1, "every chart should be the same full-size image"
