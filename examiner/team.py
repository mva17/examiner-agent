"""Подключение Экзаменатора к общей системе команды (Диспетчер, общий клиент LLM, Проверяющий).

Здесь нет импортов из кода коллег: всё подключается по «форме» объектов (duck typing),
поэтому модуль работает и в этом репозитории, и внутри общего (src/app/agents/examiner/).

1. Узел для графа Диспетчера (Павел, src/app/orchestrator/graph.py):

       from app.agents.examiner.team import make_examiner_node, examiner_is_waiting
       AGENTS["examiner"] = make_examiner_node()

   Узел принимает (state, context) и возвращает dict с answer / refused / citations / payload / steps —
   как calculator_node. Экзаменатор многоходовый (вопрос → ответ → оценка → следующий вопрос),
   поэтому Диспетчеру нужно одно правило до выбора агента:

       if examiner_is_waiting(state): route = "examiner"   # студент отвечает на вопрос допуска

   иначе ответ студента («0,01 мм») уйдёт Расчётчику.

2. Общий клиент LLM (Илья, app.llm.provider): ProviderChatModel(get_provider()) превращает
   provider.chat(messages) -> LLMResult(.text) в объект с invoke(list[BaseMessage]) -> AIMessage,
   который ждёт Экзаменатор.

3. Проверяющий (Ибрагим, modules/verifier/checker/examiner/validator.py):
   TeamQuestionVerifier(validate_examiner) проверяет вопросы «не из методички»;
   вопрос показывается студенту только при overall_status == "pass".
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from .agent import Examiner, ExaminerDeps, ExamTurn, SessionConflict
from .config import Settings, get_settings
from .schemas import Question, VerifierVerdict

_BAD_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_ROLES = {"system": "system", "human": "user", "ai": "assistant"}


# --- 1. Узел для Диспетчера -----------------------------------------------


def _safe_id(value: Any, default: str) -> str:
    """student_id из общего состояния может быть любым: приводим к формату thread_id Экзаменатора.

    Допустимый id не меняется; любой другой («Иванов И.И.») заменяется хэшем, чтобы
    разные студенты не слились в одну сессию.
    """
    text = str(value or "").strip()
    if not text:
        return default
    if not _BAD_ID_CHARS.search(text) and len(text) <= 64:
        return text
    return "h_" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def ids_from_state(state: dict, context: Any = None) -> tuple[str, str]:
    user = state.get("student_id") or getattr(context, "student_id", "") or "anon"
    return _safe_id(user, "anon"), _safe_id(state.get("chat_id"), "main")


def turn_to_text(turn: ExamTurn) -> str:
    """Один текст ответа для общего чата: оценка прошлого ответа + следующий вопрос или итог."""
    parts: list[str] = []
    grade = turn.grade
    if grade and turn.status in ("question", "finished"):
        page = f" (с. {grade['page']})" if grade.get("page") else ""
        parts.append(f"Оценка: {grade['verdict']}{page}. {grade.get('explanation', '')}".strip())
    if turn.status == "question" and turn.question:
        q = turn.question
        header = f"Вопрос {q.get('number', '')}/{q.get('max_questions', '')} [{q.get('label', '')}]"
        if q.get("kind") == "followup":
            header = "Уточняющий вопрос"
        if turn.notice and q.get("number") == 1:
            parts.append(turn.notice)
        parts.append(f"{header}\n{turn.message}")
    else:
        parts.append(turn.message)
    return "\n\n".join(p for p in parts if p)


def turn_to_update(turn: ExamTurn) -> dict:
    """ExamTurn → изменения общего состояния (поля как у calculator_node)."""
    citations = [
        f"{s['work']}, с. {s['page']}" if s.get("page") else str(s["work"])
        for s in turn.sources
        if s.get("work")
    ]
    question = turn.question or {}
    if question.get("origin") == "general":
        citations = []  # вопрос «не из методички»: ссылок на страницы нет
    update: dict = {
        "answer": turn_to_text(turn),
        "refused": turn.status == "refused",
        "citations": citations,
        "payload": {"examiner": turn.model_dump(mode="json")},
        "steps": [
            {
                "node": "examiner",
                "result": turn.status,
                "llm_calls": turn.llm_calls,
                "graph_nodes": [e.get("node") for e in turn.events[-10:]],
            }
        ],
    }
    if turn.status == "error":
        update["error"] = turn.message
    return update


class ExaminerNode:
    """Узел (state, context) -> dict для графа Диспетчера. Хранит один Examiner на процесс."""

    def __init__(self, examiner: Examiner | None = None, factory: Callable[[], Examiner] | None = None):
        self._examiner = examiner
        self._factory = factory or build_team_examiner

    @property
    def examiner(self) -> Examiner:
        if self._examiner is None:  # создаём лениво: импорт графа Диспетчера не требует ключа
            self._examiner = self._factory()
        return self._examiner

    def is_waiting(self, state: dict, context: Any = None) -> bool:
        user_id, chat_id = ids_from_state(state, context)
        return self.examiner.is_waiting(user_id, chat_id)

    def __call__(self, state: dict, context: Any = None) -> dict:
        user_id, chat_id = ids_from_state(state, context)
        text = str(state.get("question", ""))
        try:
            if self.examiner.is_waiting(user_id, chat_id):
                turn = self.examiner.answer(user_id, chat_id, text)
            else:
                turn = self.examiner.start(user_id, chat_id, text)
        except SessionConflict as exc:  # гонка двух запросов в одном чате
            turn = ExamTurn(status="error", message=str(exc))
        return turn_to_update(turn)


_default_node: ExaminerNode | None = None


def make_examiner_node(examiner: Examiner | None = None) -> ExaminerNode:
    """Узел для AGENTS["examiner"]. Без аргумента — один общий Examiner из настроек .env."""
    global _default_node
    if examiner is not None:
        return ExaminerNode(examiner)
    if _default_node is None:
        _default_node = ExaminerNode()
    return _default_node


def examiner_is_waiting(state: dict, context: Any = None, node: ExaminerNode | None = None) -> bool:
    """Правило для Диспетчера: True, если в этом чате Экзаменатор ждёт ответа студента."""
    return (node or make_examiner_node()).is_waiting(state, context)


# --- 2. Общий клиент LLM --------------------------------------------------


class ProviderChatModel:
    """Адаптер provider.chat(messages, json_out=..., temperature=...) -> .text к invoke(messages) -> AIMessage."""

    def __init__(self, provider: Any, temperature: float = 0.0):
        self.provider = provider
        self.temperature = temperature

    def invoke(self, messages: list[BaseMessage], *args, **kwargs) -> AIMessage:
        payload = [{"role": _ROLES.get(m.type, "user"), "content": str(m.content)} for m in messages]
        result = self.provider.chat(payload, temperature=self.temperature)
        usage = {
            "input_tokens": int(getattr(result, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(result, "completion_tokens", 0) or 0),
        }
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        return AIMessage(content=getattr(result, "text", result) or "", usage_metadata=usage)


def _shared_get_provider():  # pragma: no cover - есть только внутри общего репозитория
    from app.llm.provider import get_provider

    return get_provider


def build_team_examiner(settings: Settings | None = None, get_provider: Callable | None = None) -> Examiner:
    """Examiner для общей системы.

    LLM_PROVIDER=mock (по умолчанию в общем .env) → демо-модель Экзаменатора без ключа:
    mock Расчётчика не знает задач Экзаменатора. Любой другой провайдер → общий клиент
    get_provider() через ProviderChatModel: один ключ и одна модель на всю систему.
    """
    settings = settings or get_settings()
    if settings.provider in ("mock", "fake"):
        return Examiner.from_settings(replace(settings, provider="fake"))
    if settings.provider == "openai":  # отдельный ключ Экзаменатора в .env (LLM_API_KEY)
        return Examiner.from_settings(settings)
    get_provider = get_provider or _shared_get_provider()
    examiner = Examiner.from_settings(replace(settings, provider="fake"))  # поиск, память, журнал; LLM ниже
    examiner.deps.llm = ProviderChatModel(get_provider())
    return examiner


# --- 3. Проверяющий -------------------------------------------------------


class TeamQuestionVerifier:
    """Проверка вопросов «не из методички» функцией Проверяющего validate_examiner(payload, context, sources)."""

    def __init__(self, validate: Callable[[dict, dict, list[dict]], dict]):
        self.validate = validate

    def verify(self, question: Question, run: Any) -> VerifierVerdict:
        payload = {"question": question.text, "expected_answer": question.reference_answer}
        context = {"topic": question.topic, "origin": question.origin}
        sources = [s.model_dump(mode="json") for s in question.evidence]
        try:
            result = self.validate(payload, context, sources) or {}
        except Exception as exc:  # Проверяющий упал — вопрос не показываем
            result = {"overall_status": "needs_review", "issues": [f"{type(exc).__name__}"]}
        status = result.get("overall_status", "needs_review")
        reason = "; ".join(map(str, result.get("issues", [])))[:400] or status
        run.trace.append({"step": "team_verifier", "status": status})
        return VerifierVerdict(ok=status == "pass", reason=reason)
