import json

import pytest
from threading import Thread
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch

from us_macd_webapp import RequestHandler


def _start_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_health_endpoint_returns_ok() -> None:
    server, thread = _start_server()
    port = server.server_address[1]
    try:
        response = urlopen(f"http://127.0.0.1:{port}/api/health")
        data = json.load(response)
        assert data["status"] == "ok"
        assert data["market_status"] in {"regular_session", "pre_market", "after_hours", "market_closed"}
    finally:
        server.shutdown()
        thread.join()


def test_default_tickers_endpoint_returns_string() -> None:
    server, thread = _start_server()
    port = server.server_address[1]
    try:
        response = urlopen(f"http://127.0.0.1:{port}/api/default-tickers")
        data = json.load(response)
        assert isinstance(data, str)
        assert "AAPL" in data
    finally:
        server.shutdown()
        thread.join()


def test_analyze_endpoint_returns_required_fields() -> None:
    sample_result = {
        "ticker": "AAPL",
        "name": "",
        "has_bullish_divergence": True,
        "has_bearish_divergence": False,
        "buy_signal": {"trigger_type": "ma_cross", "entry_bar": 1},
        "sell_signals": [{"trigger_type": "break_sma5", "exit_bar": 2}],
        "skills": {"composite_score": 1.0},
        "earnings_warning": False,
        "chart_url": "/tmp/AAPL.png",
        "error": None,
    }

    with patch("us_macd_webapp.run_analysis", return_value=[sample_result]):
        server, thread = _start_server()
        port = server.server_address[1]
        try:
            body = json.dumps({"codes_text": "AAPL"}).encode("utf-8")
            request = Request(
                f"http://127.0.0.1:{port}/api/analyze",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            response = urlopen(request)
            data = json.load(response)
            assert data["run_id"]
            assert data["chart_url"].endswith("/AAPL.png")
            assert data["summary"]["ticker_count"] == 1
            assert data["results"][0]["ticker"] == "AAPL"
            assert data["triggered_buy_signals"][0]["ticker"] == "AAPL"
            assert data["triggered_sell_signals"][0]["ticker"] == "AAPL"
        finally:
            server.shutdown()
            thread.join()


def test_root_serves_index_html() -> None:
    server, thread = _start_server()
    port = server.server_address[1]
    try:
        response = urlopen(f"http://127.0.0.1:{port}/")
        html = response.read().decode("utf-8")
        assert "US Stock MACD Analyzer" in html
        assert "id=\"analysis-form\"" in html
        assert "name=\"codes_text\"" in html
    finally:
        server.shutdown()
        thread.join()


def test_analyze_rejects_a_json_body_that_is_not_an_object() -> None:
    """Valid JSON that is a list used to raise inside the handler and drop the connection."""
    server, thread = _start_server()
    port = server.server_address[1]
    try:
        request = Request(
            f"http://127.0.0.1:{port}/api/analyze",
            data=b"[1, 2]",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as excinfo:
            urlopen(request)
        assert excinfo.value.code == 400
        assert "object" in json.load(excinfo.value)["error"]
    finally:
        server.shutdown()
        thread.join()


def test_paths_outside_a_served_directory_are_rejected(tmp_path) -> None:
    """A sibling whose name starts with the base directory's is still outside it."""
    from us_macd_webapp import _inside

    base = tmp_path / "web_runs"
    base.mkdir()
    assert _inside(str(base), str(base / "20261115" / "AAPL.png"))
    assert _inside(str(base), str(base))
    assert not _inside(str(base), str(tmp_path / "web_runs_evil" / "x.png"))
    assert not _inside(str(base), str(base / ".." / "webapp" / "index.html"))


@pytest.mark.parametrize("params,fragment", [
    ({"fast": 26, "slow": 12}, "slow must be greater"),
    ({"fast": 0}, "at least 1"),
    ({"period": 20}, "period must be between"),
    ({"lookback": 0}, "lookback"),
])
def test_analyze_rejects_parameters_that_cannot_produce_a_result(params, fragment) -> None:
    with patch("us_macd_webapp.run_analysis") as run:
        server, thread = _start_server()
        port = server.server_address[1]
        try:
            request = Request(
                f"http://127.0.0.1:{port}/api/analyze",
                data=json.dumps({"codes_text": "AAPL", **params}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(HTTPError) as excinfo:
                urlopen(request)
            assert excinfo.value.code == 400
            assert fragment in json.load(excinfo.value)["error"]
            run.assert_not_called()
        finally:
            server.shutdown()
            thread.join()


def test_run_ids_in_the_same_second_differ() -> None:
    from us_macd_webapp import _new_run_id

    assert len({_new_run_id() for _ in range(50)}) == 50
