"""A mistyped numeric setting falls back to its default instead of failing the import."""

from us_env import env_int


def test_unset_and_blank_use_the_default(monkeypatch) -> None:
    monkeypatch.delenv("US_TEST_INT", raising=False)
    assert env_int("US_TEST_INT", 7) == 7
    monkeypatch.setenv("US_TEST_INT", "  ")
    assert env_int("US_TEST_INT", 7) == 7


def test_an_integer_is_read(monkeypatch) -> None:
    monkeypatch.setenv("US_TEST_INT", " 45 ")
    assert env_int("US_TEST_INT", 7) == 45


def test_garbage_falls_back_and_warns(monkeypatch, caplog) -> None:
    monkeypatch.setenv("US_TEST_INT", "30d")
    assert env_int("US_TEST_INT", 7) == 7
    assert "US_TEST_INT" in caplog.text
