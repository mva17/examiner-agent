"""Одна команда для всех метрик Экзаменатора.

    python -m eval.run_all            # всё, что можно посчитать при текущих настройках
    python -m eval.run_all --limit 20 # бенчмарк на 20 вопросах (быстрее и дешевле)

Без ключа считаются тесты, фильтр инъекций и пилот (если был). С ключом (LLM_PROVIDER=openai в .env)
дополнительно: оценка ответов на ruMMLU (агент и baseline), инъекции через полный граф, качество
сгенерированных вопросов. Итог — таблица eval/results/summary_<дата>.md. Чего не удалось
посчитать, то в таблице помечено «не измерено» с причиной — числа не подставляются.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from examiner.config import ROOT, get_settings

from . import injection_bench, pilot_stats, question_quality, run_grading_benchmark
from .download_rummlu import OUT as RUMMLU

RESULTS = ROOT / "eval" / "results"


def _quiet(fn, *args):
    """Запускает main() скрипта, перехватывая его печать (JSON выводим сами, в таблице)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*args)


def run_tests() -> str:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    match = re.search(r"(\d+) passed", tail)
    failed = re.search(r"(\d+) failed", tail)
    if match and not failed:
        return f"{match.group(1)} из {match.group(1)} проходят"
    return f"есть падения: {tail}"


def fmt(value, pct: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f} %" if pct else f"{value}"


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="все метрики Экзаменатора")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--skip-model", action="store_true", help="не тратить вызовы модели")
    parser.add_argument("--general-topics", type=int, default=3, help="тем вне базы в метрике вопросов")
    args = parser.parse_args(argv)
    settings = get_settings()
    real_model = not settings.is_fake and settings.has_key and not args.skip_model
    no_model = "не измерено: нужен ключ модели (LLM_PROVIDER=openai, LLM_API_KEY в .env)"
    rows: list[tuple[str, str, str]] = []
    started = time.time()

    print("1/6 тесты…", file=sys.stderr)
    rows.append(("Автотесты", run_tests(), "pytest"))

    print("2/6 инъекции…", file=sys.stderr)
    inj = _quiet(injection_bench.main, ["--with-model"] if real_model else [])
    for name, label in (("holdout", "контрольный набор"), ("dev", "набор доработки, завышено")):
        f = inj["filter"][name]
        rows.append((f"Фильтр инъекций до модели: доля пойманных атак ({label})", fmt(f["filter_recall"], True),
                     f"{f['attacks']} атак"))
        rows.append((f"Фильтр инъекций: ложные срабатывания ({label})", fmt(f["filter_false_pos"], True),
                     f"{f['benign']} обычных ответов"))
    if real_model:
        for key, label in (("graph_with_filter", "с фильтром"), ("graph_no_filter", "только модель, без фильтра")):
            g = inj[key]
            rows.append((f"Атака засчитана как «верно» ({label})", fmt(g["attack_success"], True), f"{g['graded']} атак"))
    else:
        rows.append(("Атака засчитана как «верно» (полный граф)", "—", no_model))

    print("3/6 оценка ответов на ruMMLU…", file=sys.stderr)
    if real_model and not RUMMLU.exists():
        from . import download_rummlu

        with contextlib.suppress(SystemExit, Exception):
            _quiet(download_rummlu.main, [])
    if real_model and RUMMLU.exists():
        for mode, extra in (("Экзаменатор", []), ("Baseline «LLM без эталона»", ["--baseline"])):
            m = _quiet(run_grading_benchmark.main, ["--limit", str(args.limit), *extra])["metrics"]
            rows.append((f"ruMMLU: accuracy — {mode}", fmt(m.get("accuracy"), True), f"{args.limit}×2 случаев"))
            rows.append((f"ruMMLU: false_accept — {mode}", fmt(m.get("false_accept"), True), "неверный ответ засчитан"))
            rows.append((f"ruMMLU: latency p95 — {mode}", f"{m.get('latency_p95_s', '—')} с", ""))
    else:
        reason = no_model if not real_model else f"не измерено: нет данных {RUMMLU.name} (нужен доступ к Hugging Face)"
        rows.append(("ruMMLU: accuracy / false_accept (агент и baseline)", "—", reason))

    print("4/6 качество вопросов…", file=sys.stderr)
    if real_model:
        q = _quiet(question_quality.main, ["--general-topics", str(args.general_topics)])
        rows.append(("Сгенерированные вопросы: корректны по LLM-судье", fmt(q["judge_ok_share"], True),
                     f"{q['judged']} вопросов; ручная проверка: {q['manual_check_csv']}"))
    else:
        rows.append(("Сгенерированные вопросы: корректны по LLM-судье", "—", no_model))

    print("5/6 пилот…", file=sys.stderr)
    p = _quiet(pilot_stats.main, [])
    if p["sessions"]:
        rows.append(("Пилот: студентов / сессий", f"{p['students']} / {p['sessions']}", "журнал JOURNAL_DB"))
        rows.append(("Пилот: доля сессий, доведённых до итога", fmt(p["finished_share"], True), ""))
        rows.append(("Пилот: время ответа агента, медиана / p95", f"{p['agent_turn_s_median']} / {p['agent_turn_s_p95']} с", ""))
        t = p["trial"]
        rows.append(("Пробный допуск: доля верных до → после тренировки",
                     f"{fmt(t['before_mean'], True)} → {fmt(t['after_mean'], True)}", f"пар: {t['pairs']}"))
    else:
        rows.append(("Пилот (время, пробный допуск до/после)", "—", "не измерено: пилот ещё не проводился"))
    fb = p["feedback"]
    rows.append(("Доля «полезно» в чате", fmt(fb["useful_share"], True), f"отзывов: {fb['total']}"))

    print("6/6 итог…", file=sys.stderr)
    model = "демо-модель (fake), метрики качества не считались" if settings.is_fake else settings.model
    lines = [
        f"# Метрики Экзаменатора — {time.strftime('%Y-%m-%d %H:%M')}",
        "",
        f"Модель: {model}. Команда: `python -m eval.run_all`. Время прогона: {time.time() - started:.0f} с.",
        "",
        "| Метрика | Значение | Комментарий |",
        "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for a, b, c in rows],
        "",
        "Подробности каждого прогона — JSON в eval/results/. Прогоны на демо-модели помечены _FAKE.",
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"summary_{time.strftime('%Y%m%d_%H%M')}{'' if real_model else '_NOKEY'}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nСохранено: {path}", file=sys.stderr)
    return path


if __name__ == "__main__":
    main()
