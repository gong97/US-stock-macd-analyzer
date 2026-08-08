import os
import sys
from datetime import date, timedelta
from types import ModuleType
from unittest.mock import MagicMock, patch

import pandas as pd

import us_macd_webapp
from us_macd_analyzer import BuySignal, DivergenceResult, run_analysis


def _make_sample_ohlcv_df() -> pd.DataFrame:
    # Anchor the series to today rather than a fixed date. Signals carry the
    # bar date they fired on, and the report drops anything older than
    # SIGNAL_FRESHNESS_DAYS -- a hardcoded past start date would age out of
    # that window and silently empty the report this test is asserting on.
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=120, name="date")
    closes = pd.Series([100.0 + 0.1 * i for i in range(len(dates))], index=dates)
    opens = closes - 0.3
    highs = closes + 0.4
    lows = closes - 0.6
    volumes = pd.Series([1_000_000.0] * len(dates), index=dates)
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=dates,
    )


def _make_yfinance_mock(df: pd.DataFrame, earnings_date: date) -> ModuleType:
    yf_mock = MagicMock(name="yfinance")
    yf_mock.download.return_value = df
    ticker_instance = MagicMock()
    ticker_instance.calendar = {"Earnings Date": [earnings_date]}
    yf_mock.Ticker.return_value = ticker_instance
    return yf_mock


def test_run_analysis_with_mocked_yfinance_returns_expected_structure(tmp_path) -> None:
    sample_df = _make_sample_ohlcv_df()
    earnings_date = date.today() + timedelta(days=3)
    yf_mock = _make_yfinance_mock(sample_df, earnings_date)

    with patch.dict(sys.modules, {"yfinance": yf_mock}):
        with patch("us_macd_analyzer.generate_chart") as mock_generate_chart:
            mock_generate_chart.return_value = None
            results = run_analysis([("AAPL", "Apple Inc.")], output_dir=str(tmp_path))

    assert len(results) == 1
    result = results[0]
    assert result["ticker"] == "AAPL"
    assert result["name"] == "Apple Inc."
    assert isinstance(result["buy_signal"], (dict, type(None)))
    assert isinstance(result["sell_signals"], list)
    assert result["chart_url"] is not None
    assert result["error"] is None
    assert result["earnings_warning"] in (True, False)
    assert "backtest_metrics" in result
    assert isinstance(result["backtest_metrics"], dict)
    assert "backtest_trades" in result
    assert isinstance(result["backtest_trades"], list)


def test_run_report_now_with_mocked_yfinance_and_smtp(tmp_path, monkeypatch) -> None:
    sample_df = _make_sample_ohlcv_df()
    earnings_date = date.today() + timedelta(days=3)
    yf_mock = _make_yfinance_mock(sample_df, earnings_date)

    mock_smtp = MagicMock(name="smtp_client")
    mock_server = MagicMock(name="smtp_server")
    mock_smtp.return_value.__enter__.return_value = mock_server
    mock_server.starttls.return_value = None
    mock_server.login.return_value = None
    mock_server.send_message.return_value = None

    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")
    monkeypatch.setenv("REPORT_EMAIL_TO", "recipient@example.com")
    monkeypatch.setattr(us_macd_webapp, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(us_macd_webapp, "_load_default_tickers", lambda: [("AAPL", "Apple Inc.")])

    with patch.dict(sys.modules, {"yfinance": yf_mock}):
        with patch("us_macd_analyzer.generate_chart") as mock_generate_chart:
            mock_generate_chart.return_value = None
            with patch("us_macd_webapp.smtplib.SMTP", mock_smtp):
                us_macd_webapp._run_report_now()

    # Two connections: the credential preflight before the analysis, then the
    # send afterwards. Both dial the same host and both authenticate, but only
    # the second transmits a message.
    assert mock_smtp.call_count == 2
    for call in mock_smtp.call_args_list:
        assert call.args == ("smtp.example.com", 587)
        assert call.kwargs == {"timeout": 30}

    assert mock_server.starttls.call_count == 2
    assert mock_server.login.call_count == 2
    mock_server.login.assert_called_with("sender@example.com", "secret")
    mock_server.send_message.assert_called_once()


def test_run_report_now_attaches_pdf_for_multiple_charts(tmp_path, monkeypatch) -> None:
    sample_df = _make_sample_ohlcv_df()
    earnings_date = date.today() + timedelta(days=3)
    yf_mock = _make_yfinance_mock(sample_df, earnings_date)

    mock_smtp = MagicMock(name="smtp_client")
    mock_server = MagicMock(name="smtp_server")
    mock_smtp.return_value.__enter__.return_value = mock_server
    mock_server.starttls.return_value = None
    mock_server.login.return_value = None
    mock_server.send_message.return_value = None

    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")
    monkeypatch.setenv("REPORT_EMAIL_TO", "recipient@example.com")
    monkeypatch.setattr(us_macd_webapp, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(
        us_macd_webapp,
        "_load_default_tickers",
        lambda: [("AAPL", "Apple Inc."), ("MSFT", "Microsoft Corp.")],
    )

    # The chart mock must actually create the file: _run_report_now only
    # attaches paths that exist on disk, so a no-op mock yields no attachments
    # regardless of the signals.
    # Must be a real PNG: the multi-chart path renders them into a PDF, which
    # fails on placeholder bytes.
    def fake_generate_chart(df, ticker, bullish, bearish, buy, sells, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure()
        plt.plot([1, 2, 3], [1, 4, 9])
        fig.savefig(path)
        plt.close(fig)
        return path

    # The synthetic series rises monotonically and produces no divergence, so
    # force a fired buy signal on each ticker -- this test is about attachment
    # packaging, not about detection.
    def fake_detect_buy_signal(df, bullish):
        return BuySignal(
            ticker=str(df.attrs.get("ticker", "TEST")),
            divergence=bullish,
            prerequisites_met=True,
            trigger_type="ma_cross",
            trigger_idx=len(df) - 1,
            trigger_date=df.index[-1].strftime("%Y-%m-%d"),
            trigger_price=float(df["close"].iloc[-1]),
        )

    def fake_detect_divergences(df, lookback=60, window=3, source=None):
        bullish = DivergenceResult(
            kind="bullish",
            price_idx_1=len(df) - 30,
            price_idx_2=len(df) - 5,
            macd_idx_1=len(df) - 30,
            macd_idx_2=len(df) - 5,
            price_val_1=float(df["close"].iloc[-30]),
            price_val_2=float(df["close"].iloc[-5]),
            macd_val_1=-1.0,
            macd_val_2=-0.5,
        )
        return bullish, None

    with patch.dict(sys.modules, {"yfinance": yf_mock}):
        with patch("us_macd_analyzer.generate_chart", side_effect=fake_generate_chart):
            with patch("us_macd_analyzer.detect_divergences", fake_detect_divergences):
                with patch("us_macd_analyzer.detect_buy_signal", fake_detect_buy_signal):
                    with patch("us_macd_webapp.smtplib.SMTP", mock_smtp):
                        us_macd_webapp._run_report_now()

    sent_message = mock_server.send_message.call_args.args[0]
    attachments = list(sent_message.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename().endswith(".pdf")
    assert "macd-report-" in attachments[0].get_filename()


def test_run_report_now_attaches_multiple_charts_for_multiple_signals(tmp_path, monkeypatch) -> None:
    mock_smtp = MagicMock(name="smtp_client")
    mock_server = MagicMock(name="smtp_server")
    mock_smtp.return_value.__enter__.return_value = mock_server
    mock_server.starttls.return_value = None
    mock_server.login.return_value = None
    mock_server.send_message.return_value = None

    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")
    monkeypatch.setenv("REPORT_EMAIL_TO", "recipient@example.com")
    monkeypatch.setattr(us_macd_webapp, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(
        us_macd_webapp,
        "_load_default_tickers",
        lambda: [("AAPL", "Apple Inc."), ("MSFT", "Microsoft Corp.")],
    )

    def fake_run_analysis(tickers, output_dir, **kwargs):
        os.makedirs(output_dir, exist_ok=True)
        chart_path_1 = os.path.join(output_dir, "AAPL.png")
        chart_path_2 = os.path.join(output_dir, "MSFT.png")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure()
        plt.plot([1, 2, 3], [1, 4, 9])
        fig.savefig(chart_path_1)
        plt.close(fig)
        fig = plt.figure()
        plt.plot([1, 2, 3], [9, 4, 1])
        fig.savefig(chart_path_2)
        plt.close(fig)
        return [
            {
                "ticker": "AAPL",
                "buy_signal": {"trigger_type": "ma_cross", "prerequisites_met": True},
                "sell_signals": [],
                "chart_url": chart_path_1,
            },
            {
                "ticker": "MSFT",
                "buy_signal": {"trigger_type": "ma_cross", "prerequisites_met": True},
                "sell_signals": [],
                "chart_url": chart_path_2,
            },
        ]

    monkeypatch.setattr(us_macd_webapp, "run_analysis", fake_run_analysis)

    with patch("us_macd_webapp.smtplib.SMTP", mock_smtp):
        us_macd_webapp._run_report_now()

    sent_message = mock_server.send_message.call_args.args[0]
    attachments = list(sent_message.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename().endswith(".pdf")
    assert "macd-report-" in attachments[0].get_filename()
    html = sent_message.get_body(preferencelist=("html",)).get_content()
    assert attachments[0].get_filename() in html
