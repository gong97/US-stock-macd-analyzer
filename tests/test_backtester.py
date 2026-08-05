import json
import os
from pathlib import Path

import pandas as pd
import pytest

from backtester import export_backtest_results, print_backtest_report, run_backtest, _compute_metrics
from us_macd_analyzer import BacktestMetrics, BuySignal, SellSignal, Trade


def _sample_df() -> pd.DataFrame:
    dates = pd.date_range(start="2024-01-01", periods=6, freq="B", name="date")
    opens = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    closes = [101.0, 102.0, 103.0, 104.0, 103.0, 103.5]
    return pd.DataFrame(
        {"open": opens, "high": [o + 1.0 for o in opens], "low": [o - 1.0 for o in opens], "close": closes, "volume": [1000.0] * 6},
        index=dates,
    )


def test_backtest_trade_non_overlap() -> None:
    df = _sample_df()
    buy_signals = [
        BuySignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="ma_cross", trigger_idx=0, trigger_date="2024-01-01", trigger_price=101.0),
        BuySignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="ma_cross", trigger_idx=1, trigger_date="2024-01-02", trigger_price=102.0),
    ]
    sell_signals = [SellSignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="break_sma5", trigger_idx=3, trigger_date="2024-01-04", trigger_price=104.0)]

    trades, metrics, equity_curve = run_backtest(df, buy_signals, sell_signals, signal_delay=1, commission=0.0, slippage=0.0)

    assert len(trades) == 1
    assert trades[0].entry_bar == 1
    assert trades[0].exit_bar == 3
    assert equity_curve[0] == 100000.0


def test_backtest_net_return_accounts_for_costs() -> None:
    df = pd.DataFrame(
        {"open": [100.0, 101.0, 102.0], "high": [101.0, 102.0, 103.0], "low": [99.0, 100.0, 101.0], "close": [101.0, 102.0, 103.0], "volume": [1000.0] * 3},
        index=pd.date_range(start="2024-01-01", periods=3, freq="B", name="date"),
    )
    buy_signals = [BuySignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="ma_cross", trigger_idx=0, trigger_date="2024-01-01", trigger_price=101.0)]
    sell_signals = [SellSignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="break_sma5", trigger_idx=2, trigger_date="2024-01-03", trigger_price=103.0)]

    trades, _, _ = run_backtest(df, buy_signals, sell_signals, commission=0.001, slippage=0.002)

    entry_price = 101.0 * 1.002
    exit_price = 103.0 * 0.998
    gross = (exit_price - entry_price) / entry_price
    expected_net = gross - 2 * (0.001 + 0.002)

    assert len(trades) == 1
    assert trades[0].net_return_pct == pytest.approx(expected_net * 100)


def test_equity_curve_starts_at_initial_capital() -> None:
    df = _sample_df()
    buy_signals = [BuySignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="ma_cross", trigger_idx=0, trigger_date="2024-01-01", trigger_price=101.0)]
    sell_signals = [SellSignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="break_sma5", trigger_idx=2, trigger_date="2024-01-03", trigger_price=103.0)]

    _, _, equity_curve = run_backtest(df, buy_signals, sell_signals, initial_capital=50_000.0)

    assert equity_curve[0] == 50_000.0


def test_backtest_win_rate_formula() -> None:
    df = pd.DataFrame(
        {"open": [100.0, 100.0, 100.0, 100.0, 100.0], "high": [101.0]*5, "low": [99.0]*5, "close": [101.0, 101.0, 100.0, 100.0, 99.0], "volume": [1000.0]*5},
        index=pd.date_range(start="2024-01-01", periods=5, freq="B", name="date"),
    )
    buy_signals = [
        BuySignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="ma_cross", trigger_idx=0, trigger_date="2024-01-01", trigger_price=101.0),
        BuySignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="ma_cross", trigger_idx=2, trigger_date="2024-01-03", trigger_price=101.0),
    ]
    sell_signals = [
        SellSignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="break_sma5", trigger_idx=1, trigger_date="2024-01-02", trigger_price=99.0),
        SellSignal(ticker="AAPL", divergence=None, prerequisites_met=True, trigger_type="break_sma5", trigger_idx=4, trigger_date="2024-01-05", trigger_price=100.0),
    ]

    _, metrics, _ = run_backtest(df, buy_signals, sell_signals, signal_delay=0, commission=0.0, slippage=0.0)

    assert metrics.total_trades == 2
    assert metrics.win_rate == pytest.approx(0.5)


def test_export_backtest_results_writes_json(tmp_path: Path) -> None:
    trade = Trade(
        ticker="AAPL",
        entry_bar=1,
        entry_date="2024-01-02",
        entry_price=101.0,
        exit_bar=2,
        exit_date="2024-01-03",
        exit_price=102.0,
        gross_return_pct=0.99,
        net_return_pct=0.89,
        hold_days=1,
        trigger_type="ma_cross",
    )
    metrics = BacktestMetrics(
        total_trades=1,
        win_rate=1.0,
        total_return=0.01,
        annualized_return=0.05,
        avg_return=0.01,
        median_return=0.01,
        std_return=0.0,
        max_win=0.01,
        max_loss=0.01,
        avg_win=0.01,
        avg_loss=0.0,
        profit_factor=1.0,
        avg_hold_days=1.0,
        max_drawdown=0.0,
        sharpe_ratio=1.0,
        calmar_ratio=1.0,
        expectancy=0.01,
    )
    output_path = tmp_path / "backtest.json"

    export_backtest_results([trade], metrics, [100000.0, 101000.0], str(output_path))

    assert output_path.exists()
    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["metrics"]["total_trades"] == 1
    assert data["trades"][0]["ticker"] == "AAPL"


def test_print_backtest_report_contains_english_field_names(capsys) -> None:
    metrics = BacktestMetrics(
        total_trades=1,
        win_rate=0.5,
        total_return=0.01,
        annualized_return=0.02,
        avg_return=0.01,
        median_return=0.01,
        std_return=0.0,
        max_win=0.01,
        max_loss=-0.01,
        avg_win=0.01,
        avg_loss=-0.01,
        profit_factor=1.0,
        avg_hold_days=1.0,
        max_drawdown=0.01,
        sharpe_ratio=1.0,
        calmar_ratio=1.0,
        expectancy=0.005,
    )
    trades = [
        Trade(
            ticker="AAPL",
            entry_bar=1,
            entry_date="2024-01-02",
            entry_price=101.0,
            exit_bar=2,
            exit_date="2024-01-03",
            exit_price=102.0,
            gross_return_pct=1.0,
            net_return_pct=0.9,
            hold_days=1,
            trigger_type="ma_cross",
        )
    ]

    print_backtest_report(metrics, trades)
    output = capsys.readouterr().out

    for label in [
        "Backtest Report",
        "Total Trades:",
        "Win Rate:",
        "Total Return:",
        "Annualized Return:",
        "Average Return:",
        "Median Return:",
        "Std Return:",
        "Max Win:",
        "Max Loss:",
        "Average Win:",
        "Average Loss:",
        "Profit Factor:",
        "Average Hold Days:",
        "Max Drawdown:",
        "Sharpe Ratio:",
        "Calmar Ratio:",
        "Expectancy:",
        "Trades:",
    ]:
        assert label in output
