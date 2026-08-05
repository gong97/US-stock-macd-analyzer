"""
backtester.py — Historical Simulation and Performance Metrics Module

Responsibilities:
  - Simulate trades from detected buy and sell signals on historical OHLCV data
  - Apply configurable commission and slippage to entry and exit prices
  - Prevent overlapping trades (new entry only after previous exit)
  - Build an equity curve starting from initial_capital
  - Compute 17 aggregate performance metrics (win rate, Sharpe, Calmar, etc.)
  - Export per-trade detail and aggregate metrics to a JSON file
  - Print a formatted English-language report to stdout

Trade simulation rules:
  - Entry: open price of the bar `signal_delay` bars after the trigger bar
  - Exit: close price of the first sell signal bar after entry,
          or close of the `max_hold_days` bar, whichever comes first
  - gross_return_pct = (exit_price - entry_price) / entry_price * 100
  - net_return_pct = gross_return_pct - 2 * (commission + slippage) * 100

All output text is English/ASCII only — no CJK characters.
"""

from __future__ import annotations

import json
import math
from statistics import mean, median, pstdev

import pandas as pd

from us_macd_analyzer import BuySignal, SellSignal, Trade, BacktestMetrics


def _compute_metrics(
    trades: list[Trade],
    equity_curve: list[float],
    initial_capital: float,
) -> BacktestMetrics:
    total_trades = len(trades)
    returns = [t.net_return_pct / 100.0 for t in trades]
    win_trades = [r for r in returns if r > 0]
    loss_trades = [r for r in returns if r < 0]
    win_rate = float(len(win_trades) / total_trades) if total_trades > 0 else 0.0
    total_return = float(equity_curve[-1] / initial_capital - 1.0) if equity_curve else 0.0

    total_days = sum((t.hold_days for t in trades), 0)
    if total_trades > 0 and total_days > 0:
        annualized_return = float((1.0 + total_return) ** (252.0 / total_days) - 1.0)
    else:
        annualized_return = 0.0

    avg_return = float(mean(returns)) if returns else 0.0
    median_return = float(median(returns)) if returns else 0.0
    std_return = float(pstdev(returns)) if len(returns) > 1 else 0.0
    max_win = float(max(returns)) if returns else 0.0
    max_loss = float(min(returns)) if returns else 0.0
    avg_win = float(mean(win_trades)) if win_trades else 0.0
    avg_loss = float(mean(loss_trades)) if loss_trades else 0.0
    profit_factor = float(sum(win_trades) / abs(sum(loss_trades))) if loss_trades and sum(loss_trades) != 0 else (float("inf") if win_trades else 0.0)
    avg_hold_days = float(mean((t.hold_days for t in trades))) if trades else 0.0

    peak_equity = initial_capital
    max_drawdown = 0.0
    for equity in equity_curve:
        if equity > peak_equity:
            peak_equity = equity
        drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
        max_drawdown = max(max_drawdown, drawdown)

    sharpe_ratio = float((mean(returns) / std_return * math.sqrt(252.0)) if std_return > 0 else 0.0)
    calmar_ratio = float(annualized_return / max_drawdown) if max_drawdown > 0 else 0.0
    expectancy = float((win_rate * avg_win) + ((1.0 - win_rate) * avg_loss)) if total_trades > 0 else 0.0

    return BacktestMetrics(
        total_trades=total_trades,
        win_rate=win_rate,
        total_return=total_return,
        annualized_return=annualized_return,
        avg_return=avg_return,
        median_return=median_return,
        std_return=std_return,
        max_win=max_win,
        max_loss=max_loss,
        avg_win=avg_win,
        avg_loss=avg_loss,
        profit_factor=profit_factor,
        avg_hold_days=avg_hold_days,
        max_drawdown=max_drawdown,
        sharpe_ratio=sharpe_ratio,
        calmar_ratio=calmar_ratio,
        expectancy=expectancy,
    )


def run_backtest(
    df: pd.DataFrame,
    buy_signals: list[BuySignal],
    sell_signals: list[SellSignal],
    initial_capital: float = 100_000.0,
    commission: float = 0.0,
    slippage: float = 0.0005,
    signal_delay: int = 1,
    max_hold_days: int = 60,
) -> tuple[list[Trade], BacktestMetrics, list[float]]:
    """Simulate trades, return (trades, metrics, equity_curve)."""
    trades: list[Trade] = []
    equity_curve: list[float] = [float(initial_capital)]
    equity = float(initial_capital)
    last_exit_bar = -1

    for buy in sorted(buy_signals, key=lambda s: s.trigger_idx or 0):
        if buy.trigger_idx is None or buy.trigger_idx <= last_exit_bar:
            continue

        entry_bar = buy.trigger_idx + signal_delay
        if entry_bar >= len(df):
            continue

        entry_price = df["open"].iloc[entry_bar] * (1.0 + slippage)

        exit_bar = min(entry_bar + max_hold_days, len(df) - 1)
        for sell in sell_signals:
            if sell.trigger_idx is not None and sell.trigger_idx > entry_bar:
                exit_bar = min(exit_bar, sell.trigger_idx)
                break

        exit_price = df["close"].iloc[exit_bar] * (1.0 - slippage)
        gross_return = (exit_price - entry_price) / entry_price
        net_return = gross_return - 2.0 * (commission + slippage)

        equity *= 1.0 + net_return
        equity_curve.append(equity)
        last_exit_bar = exit_bar

        trades.append(Trade(
            ticker=buy.ticker,
            entry_bar=entry_bar,
            entry_date=str(df.index[entry_bar].date()),
            entry_price=float(entry_price),
            exit_bar=exit_bar,
            exit_date=str(df.index[exit_bar].date()),
            exit_price=float(exit_price),
            gross_return_pct=float(gross_return * 100.0),
            net_return_pct=float(net_return * 100.0),
            hold_days=exit_bar - entry_bar,
            trigger_type=buy.trigger_type,
        ))

    metrics = _compute_metrics(trades, equity_curve, initial_capital)
    return trades, metrics, equity_curve


def _sanitize_json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def export_backtest_results(
    trades: list[Trade],
    metrics: BacktestMetrics,
    equity_curve: list[float],
    output_path: str,
) -> None:
    """Write results to JSON file."""
    payload = {
        "trades": [t.__dict__ for t in trades],
        "metrics": {k: _sanitize_json_value(v) for k, v in metrics.__dict__.items()},
        "equity_curve": [float(x) for x in equity_curve],
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def print_backtest_report(
    metrics: BacktestMetrics,
    trades: list[Trade],
) -> None:
    """Print formatted English-language report to stdout."""
    print("Backtest Report")
    print("--------------")
    print(f"Total Trades: {metrics.total_trades}")
    print(f"Win Rate: {metrics.win_rate:.2%}")
    print(f"Total Return: {metrics.total_return:.2%}")
    print(f"Annualized Return: {metrics.annualized_return:.2%}")
    print(f"Average Return: {metrics.avg_return:.2%}")
    print(f"Median Return: {metrics.median_return:.2%}")
    print(f"Std Return: {metrics.std_return:.2%}")
    print(f"Max Win: {metrics.max_win:.2%}")
    print(f"Max Loss: {metrics.max_loss:.2%}")
    print(f"Average Win: {metrics.avg_win:.2%}")
    print(f"Average Loss: {metrics.avg_loss:.2%}")
    print(f"Profit Factor: {metrics.profit_factor:.2f}")
    print(f"Average Hold Days: {metrics.avg_hold_days:.1f}")
    print(f"Max Drawdown: {metrics.max_drawdown:.2%}")
    print(f"Sharpe Ratio: {metrics.sharpe_ratio:.2f}")
    print(f"Calmar Ratio: {metrics.calmar_ratio:.2f}")
    print(f"Expectancy: {metrics.expectancy:.2%}")
    if trades:
        print("\nTrades:")
        for trade in trades:
            print(
                f"{trade.ticker}: entry={trade.entry_date} exit={trade.exit_date} "
                f"gross={trade.gross_return_pct:.2f}% net={trade.net_return_pct:.2f}% "
                f"hold_days={trade.hold_days} trigger={trade.trigger_type}"
            )
