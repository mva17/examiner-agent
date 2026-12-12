"""КП3: сессии в SQLite, «пробный допуск», журнал пилота, учёт токенов."""

from dataclasses import replace

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from api.main import create_app
from examiner.agent import Examiner
from examiner.config import get_settings
from examiner.fake_llm import FakeExamLLM
from tests.fakes import ScriptedLLM, make_examiner

U = "student1"
TOPIC = "Проверь меня по теме микрометр"


def grade(verdict, followup=None, page=3):
    return {"verdict": verdict, "explanation": f"оценка: {verdict}", "missing": [], "page": page, "followup_question": followup}


def test_unfinished_session_survives_server_restart():
    first = Examiner.from_settings()
    turn = first.start(U, "c1", TOPIC)
    assert turn.status == "question"
    del first  # «перезапуск сервера»: новый объект, тот же файл CHECKPOINT_DB

    second = Examiner.from_settings()
    assert second.is_waiting(U, "c1")
    turn = second.answer(U, "c1", "не знаю")
    assert turn.grade["verdict"] == "неверно"
    assert turn.question["number"] == 2


def test_trial_mode_asks_control_questions_without_hints_or_followups():
    llm = ScriptedLLM({"grade_answer": [grade("частично", "А подробнее?")]})
    ex = make_examiner(llm)
    turn = ex.start(U, "c1", TOPIC, mode="trial")
    assert turn.mode == "trial"
    assert "Пробный допуск" in turn.notice
    assert turn.question["kind"] == "control"
    assert "generate_from_manual" not in llm.calls  # одинаковые вопросы «до» и «после»

    turn = ex.answer(U, "c1", "0,01")
    assert turn.status == "question"
    assert turn.question["kind"] == "control"  # уточнения нет
    assert turn.grade is None and turn.score is None  # оценка скрыта до конца
    assert turn.question["last_grade"] is None

    turn = ex.answer(U, "c1", "не знаю")  # правильный ответ тоже не показывается
    assert turn.grade is None

    turn = ex.answer(U, "c1", "стоп")
    assert turn.status == "finished"
    assert turn.message.startswith("Пробный допуск.")
    assert "Разбор ответов" in turn.message
    assert [r["verdict"] for r in turn.review] == ["частично", "неверно"]
    assert turn.total == len(turn.review)


def test_trial_order_does_not_depend_on_past_mistakes():
    llm = ScriptedLLM({"grade_answer": [grade("неверно")] * 10})
    ex = make_examiner(llm)
    first = ex.start(U, "a", TOPIC, mode="trial").question["question"]
    ex.answer(U, "a", "0,1")
    ex.answer(U, "a", "стоп")
    ex.start(U, "b", TOPIC)  # тренировка ставит ошибки первыми
    again = ex.start(U, "c", TOPIC, mode="trial").question["question"]
    assert again == first


def test_bad_mode_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        make_examiner().start(U, "c1", TOPIC, mode="exam")


def test_journal_records_sessions_turns_and_times():
    ex = Examiner.from_settings()
    ex.start(U, "c1", TOPIC, mode="trial")
    ex.answer(U, "c1", "не знаю")
    ex.answer(U, "c1", "стоп")
    ex.start(U, "c1", "маятник")  # вторая сессия в том же чате

    sessions = ex.journal.sessions()
    assert [s["session_no"] for s in sessions] == [1, 2]
    trial, train = sessions
    assert trial["mode"] == "trial" and trial["status"] == "finished"
    assert trial["score"] == 0 and trial["total"] == 1
    assert trial["work"] == "ДЕМО-1" and trial["finished"] >= trial["started"]
    assert train["mode"] == "train" and train["status"] == "question" and train["finished"] is None

    turns = ex.journal.turns()
    assert [t["kind"] for t in turns] == ["start", "answer", "answer", "start"]
    assert turns[1]["verdict"] == "неверно" and turns[1]["llm_calls"] == 0  # «не знаю» без модели
    assert turns[0]["llm_calls"] == 2  # пробный допуск: тема + релевантность, без генерации
    assert all(t["elapsed_s"] >= 0 for t in turns)


class CountingLLM(FakeExamLLM):
    """Демо-модель, которая сообщает токены, как настоящий провайдер."""

    def invoke(self, messages, *args, **kwargs):
        reply = super().invoke(messages, *args, **kwargs)
        return AIMessage(content=reply.content, usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})


def test_tokens_and_cost_are_counted_per_session():
    ex = make_examiner(CountingLLM())
    turn = ex.start(U, "c1", TOPIC)
    assert (turn.tokens_in, turn.tokens_out) == (100 * turn.llm_calls, 20 * turn.llm_calls)
    assert turn.cost_rub is None  # цена не задана — стоимость не выдумываем

    ex.deps.settings = replace(get_settings(), price_in_per_1m=10.0, price_out_per_1m=30.0)
    turn = ex.answer(U, "c1", "0,01 мм")
    expected = (turn.tokens_in * 10 + turn.tokens_out * 30) / 1e6
    assert turn.cost_rub == round(expected, 4)


def test_api_chat_starts_trial_mode():
    client = TestClient(create_app(make_examiner()))
    r = client.post("/chat", json={"user_id": U, "chat_id": "c1", "message": TOPIC, "mode": "trial"})
    assert r.status_code == 200 and r.json()["mode"] == "trial"
    r = client.post("/chat", json={"user_id": U, "chat_id": "c2", "message": TOPIC, "mode": "exam"})
    assert r.status_code == 422
