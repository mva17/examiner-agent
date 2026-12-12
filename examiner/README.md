# Экзаменатор — тренажёр допуска к лабораторной

Агент задаёт вопросы по теме лабораторной работы по одному, оценивает ответ («верно / частично / неверно») со ссылкой на страницу методички, на неполный ответ задаёт уточняющий вопрос и запоминает слабые темы. Граф LangGraph из 13 узлов.

Исходный репозиторий модуля (тесты, бенчмарк, документация): https://github.com/mva17/examiner-agent

## Состав

| Путь | Что это |
|---|---|
| `src/app/agents/examiner/` | пакет Экзаменатора; импорты внутри пакета относительные |
| `src/app/agents/examiner/team.py` | подключение к общей системе: узел для графа Диспетчера, адаптер общего клиента LLM, адаптер Проверяющего |
| `data/manuals_demo/` | ДЕМО-тексты (микрометр, маятник) для работы без базы методичек. **Это не методички НИЯУ МИФИ** |

## Подключение к графу

```python
# src/app/orchestrator/graph.py
from app.agents.examiner.team import make_examiner_node
AGENTS["examiner"] = make_examiner_node()

# src/app/orchestrator/dispatcher.py — первой проверкой в Dispatcher.route()
from app.agents.examiner.team import examiner_is_waiting
if examiner_is_waiting(state, self.context):
    return self._pick("examiner", "rule: студент отвечает на вопрос допуска")
```

Экзаменатор задаёт вопросы по одному, поэтому, пока он ждёт ответа в этом чате, следующее сообщение студента должно идти ему, а не Расчётчику.

Узел возвращает те же поля, что `calculator_node`: `answer`, `refused`, `citations`, `payload["examiner"]`, `steps` (при сбое модели также `error`). Сессия хранится отдельно для каждой пары `student_id` + `chat_id` (если `chat_id` нет, используется `main`).

## Зависимости

```
langgraph>=1.0,<2
langgraph-checkpoint-sqlite>=3,<4
langchain-core>=1.0,<2
langchain-openai>=1.0,<2
pydantic>=2.7,<3
python-dotenv>=1.0
```

## Настройки (.env)

```ini
MANUALS_DIR=data/manuals_demo
MEMORY_DB=var/examiner_memory.sqlite3
MAX_QUESTIONS=5
MAX_LLM_CALLS=40
```

- `LLM_PROVIDER=mock`: встроенная демо-модель Экзаменатора, ключ не нужен.
- `LLM_PROVIDER=openrouter` или `local`: общий клиент `get_provider()`, один ключ на всю систему.

## Проверяющий

Вопросы «не из методички» перед показом проверяются:

```python
from app.agents.examiner.team import TeamQuestionVerifier
deps.verifier = TeamQuestionVerifier(validate_examiner)  # modules/verifier/checker/examiner/validator.py
```

Студент видит вопрос, только если проверка вернула `overall_status == "pass"`.
