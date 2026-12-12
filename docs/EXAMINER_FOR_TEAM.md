# Экзаменатор (тренажёр допуска) — как подключить

Автор модуля: Масляев Вячеслав. Исходный репозиторий с тестами (79 шт.), бенчмарком и документацией: https://github.com/mva17/examiner-agent

## Что в этом наборе

| Путь | Что это |
|---|---|
| `src/app/agents/examiner/` | пакет Экзаменатора (граф LangGraph, 13 узлов). Импорты внутри пакета относительные, чужие файлы он не импортирует |
| `src/app/agents/examiner/team.py` | подключение к общей системе: узел для Диспетчера, адаптер общего клиента LLM, адаптер Проверяющего |
| `data/manuals_demo/` | **ДЕМО-тексты** (микрометр, маятник) для проверки без базы. **Это не методички НИЯУ МИФИ** |

Ни один существующий файл набор не перезаписывает.

## Павлу: 2 правки в Диспетчере

```python
# src/app/orchestrator/graph.py
from app.agents.examiner.team import make_examiner_node
AGENTS["examiner"] = make_examiner_node()          # вместо _not_connected("Экзаменатор")

# src/app/orchestrator/dispatcher.py — первой строкой проверки в Dispatcher.route():
from app.agents.examiner.team import examiner_is_waiting
if examiner_is_waiting(state, self.context):
    return self._pick("examiner", "rule: студент отвечает на вопрос допуска")
```

Второе правило нужно, потому что Экзаменатор задаёт вопросы по одному: ответ студента («0,01 мм») без него уйдёт Расчётчику.

Узел возвращает те же поля, что `calculator_node`: `answer`, `refused`, `citations`, `payload["examiner"]`, `steps` (и `error` при сбое модели). Если в состоянии есть `chat_id`, у каждого чата своя сессия; иначе используется `main`.

## Зависимости (дописать в requirements.txt)

```
langgraph>=1.0,<2
langchain-core>=1.0,<2
langchain-openai>=1.0,<2
pydantic>=2.7,<3
python-dotenv>=1.0
```

## Настройки (.env)

```ini
# Экзаменатор
MANUALS_DIR=data/manuals_demo        # пока база Оскара не подключена
MEMORY_DB=var/examiner_memory.sqlite3
MAX_QUESTIONS=5
MAX_LLM_CALLS=40
```

Модель: при `LLM_PROVIDER=mock` работает встроенная демо-модель Экзаменатора (mock Расчётчика не знает его задач). При `openrouter` или `local` используется общий клиент `get_provider()`, то есть ключ один на всю систему.

## Проверяющий Ибрагима (вопросы «не из методички»)

```python
from app.agents.examiner.team import TeamQuestionVerifier
# validate_examiner из modules/verifier/checker/examiner/validator.py
deps.verifier = TeamQuestionVerifier(validate_examiner)
```

Студент видит вопрос только при `overall_status == "pass"`.
