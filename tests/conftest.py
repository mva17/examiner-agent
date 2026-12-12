import pytest


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch, tmp_path):
    """Тесты всегда на демо-модели, с временными файлами памяти и логов."""
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("SEARCH_BACKEND", "bm25")
    monkeypatch.setenv("MEMORY_DB", str(tmp_path / "memory.sqlite3"))
    monkeypatch.setenv("FEEDBACK_LOG", str(tmp_path / "feedback.jsonl"))
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "sessions.sqlite3"))
    monkeypatch.setenv("JOURNAL_DB", str(tmp_path / "journal.sqlite3"))
    monkeypatch.setenv("PRICE_IN_RUB_PER_1M", "0")
    monkeypatch.setenv("PRICE_OUT_RUB_PER_1M", "0")
    monkeypatch.setenv("MAX_QUESTIONS", "5")
    monkeypatch.setenv("MAX_LLM_CALLS", "40")
    monkeypatch.setenv("LLM_MIN_INTERVAL_S", "0")
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
