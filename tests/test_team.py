"""Подключение к общей системе: узел Диспетчера, общий клиент LLM, Проверяющий.

Код коллег не импортируется: проверяем «форму», которую ждут их модули
(узел (state, context) -> dict как у calculator_node, provider.chat(...) -> .text,
validate_examiner(payload, context, sources) -> {"overall_status": ...}).
"""

from types import SimpleNamespace

from langchain_core.messages import HumanMessage, SystemMessage

from examiner.fake_llm import FakeExamLLM
from examiner.team import (
    ExaminerNode,
    ProviderChatModel,
    TeamQuestionVerifier,
    examiner_is_waiting,
    ids_from_state,
)
from tests.fakes import ScriptedLLM, make_examiner

TOPIC = "Проверь меня по теме микрометр"
CTX = SimpleNamespace(student_id="anon")  # как AgentContext у Павла


def test_node_starts_session_and_returns_dispatcher_fields():
    node = ExaminerNode(make_examiner())
    update = node({"question": TOPIC, "student_id": "s1"}, CTX)
    assert set(update) >= {"answer", "refused", "citations", "payload", "steps"}
    assert update["refused"] is False
    assert update["payload"]["examiner"]["status"] == "question"
    assert "Вопрос 1/" in update["answer"]
    assert update["citations"] and "с." in update["citations"][0]
    assert update["steps"][0]["node"] == "examiner"


def test_node_continues_session_with_students_answer():
    node = ExaminerNode(make_examiner())
    state = {"question": TOPIC, "student_id": "s1"}
    node(state, CTX)
    assert examiner_is_waiting(state, CTX, node=node)  # правило для Диспетчера
    update = node({**state, "question": "не знаю"}, CTX)
    assert update["answer"].startswith("Оценка: неверно")
    assert update["payload"]["examiner"]["grade"]["verdict"] == "неверно"


def test_stop_finishes_and_dispatcher_rule_turns_off():
    node = ExaminerNode(make_examiner())
    state = {"question": TOPIC, "student_id": "s1"}
    node(state, CTX)
    update = node({**state, "question": "стоп"}, CTX)
    assert update["payload"]["examiner"]["status"] == "finished"
    assert not examiner_is_waiting(state, CTX, node=node)


def test_not_physics_is_marked_refused():
    update = ExaminerNode(make_examiner())({"question": "Как приготовить борщ?"}, CTX)
    assert update["refused"] is True


def test_any_student_id_is_accepted_and_chats_are_separate():
    ivanov, _ = ids_from_state({"student_id": "Иванов И.И."}, CTX)
    petrov, _ = ids_from_state({"student_id": "Петров П.П."}, CTX)
    assert ivanov != petrov and ivanov.startswith("h_")  # разные студенты — разные сессии
    assert ids_from_state({"student_id": "s1", "chat_id": "c 1"}, CTX)[0] == "s1"
    assert ids_from_state({}, SimpleNamespace(student_id="ctx-user")) == ("ctx-user", "main")
    node = ExaminerNode(make_examiner())
    node({"question": TOPIC, "student_id": "Иванов И.И.", "chat_id": "a"}, CTX)
    assert examiner_is_waiting({"student_id": "Иванов И.И.", "chat_id": "a"}, CTX, node=node)
    assert not examiner_is_waiting({"student_id": "Иванов И.И.", "chat_id": "b"}, CTX, node=node)


def test_general_questions_have_no_page_citations():
    llm = ScriptedLLM({"check_relevance": [{"relevant": False, "work": None, "reason": "не то"}] * 3})
    update = ExaminerNode(make_examiner(llm))({"question": "закон Кулона", "student_id": "s1"}, CTX)
    assert update["payload"]["examiner"]["question"]["origin"] == "general"
    assert update["citations"] == []


def test_model_error_is_passed_to_shared_state():
    llm = ScriptedLLM(fail_on={"extract_topic"})
    update = ExaminerNode(make_examiner(llm))({"question": TOPIC, "student_id": "s1"}, CTX)
    assert update["payload"]["examiner"]["status"] == "error"
    assert "error" in update


class FakeProvider:
    """Форма общего клиента: chat(messages, *, images=None, json_out=False, temperature=0.2) -> LLMResult."""

    def __init__(self):
        self.inner = FakeExamLLM()
        self.seen = []

    def chat(self, messages, *, images=None, json_out=False, temperature=0.2):
        self.seen.append((messages, temperature))
        lc = [SystemMessage(content=messages[0]["content"])] + [HumanMessage(content=m["content"]) for m in messages[1:]]
        return SimpleNamespace(text=self.inner.invoke(lc).content)


def test_provider_adapter_maps_roles_and_temperature():
    provider = FakeProvider()
    reply = ProviderChatModel(provider).invoke([SystemMessage(content="[[TASK:extract_topic]] s"), HumanMessage(content="u")])
    messages, temperature = provider.seen[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert temperature == 0.0
    assert reply.content


def test_whole_session_runs_through_shared_provider():
    provider = FakeProvider()
    turn = make_examiner(ProviderChatModel(provider)).start("s1", "c1", TOPIC)
    assert turn.status == "question"
    assert len(provider.seen) == turn.llm_calls == 3


def _general_examiner(validate):
    llm = ScriptedLLM({"check_relevance": [{"relevant": False, "work": None}] * 3})
    return make_examiner(llm, verifier=TeamQuestionVerifier(validate))


def test_team_verifier_pass_shows_question_with_payload_in_their_format():
    calls = []

    def validate(payload, context, sources):
        calls.append(payload)
        return {"overall_status": "pass", "issues": []}

    turn = _general_examiner(validate).start("s1", "c1", "закон Кулона")
    assert turn.status == "question"
    assert set(calls[0]) == {"question", "expected_answer"}


def test_team_verifier_revise_or_crash_hides_questions():
    revise = _general_examiner(lambda p, c, s: {"overall_status": "revise", "issues": ["неоднозначно"]})
    assert revise.start("s1", "c1", "закон Кулона").status == "refused"

    def crash(p, c, s):
        raise RuntimeError("нет ключа")

    assert _general_examiner(crash).start("s1", "c1", "закон Кулона").status == "refused"


def test_team_factory_uses_demo_model_for_mock_and_shared_provider_otherwise():
    from dataclasses import replace

    from examiner.config import get_settings
    from examiner.team import build_team_examiner

    base = replace(get_settings(), memory_db=":memory:")
    mock = build_team_examiner(replace(base, provider="mock"))
    assert isinstance(mock.deps.llm, FakeExamLLM)

    provider = FakeProvider()
    shared = build_team_examiner(replace(base, provider="openrouter"), get_provider=lambda: provider)
    assert isinstance(shared.deps.llm, ProviderChatModel)
    assert shared.start("s1", "c1", TOPIC).status == "question"
    assert provider.seen  # вызовы ушли в общий клиент
