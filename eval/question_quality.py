"""Метрика «доля корректных сгенерированных вопросов» (цель с КП1: ≥ 90 %).

    python -m eval.question_quality                     # сгенерировать вопросы графом + LLM-судья + CSV
    python -m eval.question_quality --score eval/results/questions_<...>.csv   # после ручной проверки

1. Вопросы берутся из настоящего графа Экзаменатора (узлы plan_manual / plan_general, с проверкой
   вопросов «не из методички»), считаются только сгенерированные моделью (kind=generated);
   контрольные вопросы методички написаны людьми и в метрику не входят.
2. Каждый вопрос оценивает LLM-судья (отдельный промпт judge_question; модель — --judge-model,
   по умолчанию та же, что генерирует, — это ограничение, оно указано в отчёте).
3. 30 вопросов (случайно, seed) выгружаются в CSV с пустыми столбцами human_ok / human_comment
   для ручной проверки. --score считает долю корректных по человеку и согласие судьи с человеком.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

from examiner import prompts
from examiner.agent import Examiner, ExaminerDeps
from examiner.config import ROOT, get_settings
from examiner.llm import CallBudget, LLMError, ask_json, build_llm
from examiner.schemas import Question, VerifierVerdict

MANUAL_TOPICS = ["микрометр", "математический маятник"]
GENERAL_TOPICS = [
    "закон Кулона", "закон Ома для участка цепи", "удельная теплоёмкость", "закон Гука",
    "момент инерции", "изопроцессы в идеальном газе", "дифракционная решётка", "фотоэффект",
]
CSV_FIELDS = [
    "id", "topic", "origin", "label", "question", "reference_answer", "manual_quote",
    "judge_ok", "judge_reason", "human_ok", "human_comment",
]


def collect_questions(examiner: Examiner, topics: list[str]) -> list[Question]:
    """Запускает сессию по каждой теме и забирает очередь вопросов из состояния графа."""
    out: list[Question] = []
    for topic in topics:
        chat = uuid.uuid4().hex[:12]
        turn = examiner.start("qquality", chat, f"Проверь меня по теме {topic}")
        state = examiner.graph.get_state(examiner._config("qquality", chat)).values
        for raw in state.get("queue", []):
            q = Question.model_validate(raw)
            if q.kind == "generated":
                out.append(q)
        if turn.status == "question":
            examiner.answer("qquality", chat, "стоп")
    return out


def judge(questions: list[Question], llm, budget_limit: int = 1000) -> list[VerifierVerdict | None]:
    budget = CallBudget(budget_limit)
    verdicts: list[VerifierVerdict | None] = []
    for q in questions:
        system, user = prompts.judge_question(q)
        try:
            verdicts.append(ask_json(llm, system, user, VerifierVerdict, budget, step="judge_question"))
        except LLMError:
            verdicts.append(None)
    return verdicts


def export_csv(path: Path, questions: list[Question], verdicts: list, n: int, seed: int) -> list[int]:
    idx = list(range(len(questions)))
    random.Random(seed).shuffle(idx)
    chosen = sorted(idx[:n])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig — чтобы Excel открыл кириллицу
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, delimiter=";")
        w.writeheader()
        for i in chosen:
            q, v = questions[i], verdicts[i]
            w.writerow({
                "id": q.id, "topic": q.topic, "origin": q.origin, "label": q.label, "question": q.text,
                "reference_answer": q.reference_answer,
                "manual_quote": q.evidence[0].quote[:500] if q.evidence else "",
                "judge_ok": "" if v is None else int(v.ok), "judge_reason": "" if v is None else v.reason,
                "human_ok": "", "human_comment": "",
            })
    return chosen


def score_csv(path: Path) -> dict:
    """После ручной проверки: human_ok = 1 (корректный) / 0 (нет)."""
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    marked = [r for r in rows if r["human_ok"].strip() in ("0", "1")]
    both = [r for r in marked if r["judge_ok"].strip() in ("0", "1")]
    ok = sum(r["human_ok"].strip() == "1" for r in marked)
    agree = sum(r["human_ok"].strip() == r["judge_ok"].strip() for r in both)
    return {
        "rows": len(rows),
        "human_marked": len(marked),
        "human_correct_share": round(ok / len(marked), 3) if marked else None,
        "judge_human_agreement": round(agree / len(both), 3) if both else None,
        "by_origin": {
            o: round(sum(r["human_ok"].strip() == "1" for r in marked if r["origin"] == o)
                     / max(1, sum(r["origin"] == o for r in marked)), 3)
            for o in sorted({r["origin"] for r in marked})
        },
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="доля корректных сгенерированных вопросов")
    parser.add_argument("--score", type=Path, help="CSV после ручной проверки")
    parser.add_argument("--sample", type=int, default=30)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--judge-model", default="", help="другая модель того же провайдера для судьи")
    parser.add_argument("--general-topics", type=int, default=len(GENERAL_TOPICS), help="сколько тем вне базы (экономия)")
    parser.add_argument("--allow-fake", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    args = parser.parse_args(argv)

    if args.score:
        result = score_csv(args.score)
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return result

    settings = get_settings()
    if settings.is_fake and not args.allow_fake:
        sys.exit("Демо-модель не годится для метрик. Задайте ключ в .env или добавьте --allow-fake.")
    suffix = "_FAKE" if settings.is_fake else ""
    examiner = Examiner(ExaminerDeps.from_settings(replace(settings, memory_db=Path(":memory:"))))
    started = time.perf_counter()
    questions = collect_questions(examiner, MANUAL_TOPICS + GENERAL_TOPICS[: args.general_topics])
    judge_settings = replace(settings, model=args.judge_model) if args.judge_model else settings
    verdicts = judge(questions, build_llm(judge_settings))
    judged = [v for v in verdicts if v is not None]
    stamp = time.strftime("%Y%m%d_%H%M")
    csv_path = args.out / f"questions_{stamp}{suffix}.csv"
    export_csv(csv_path, questions, verdicts, args.sample, args.seed)
    result = {
        "model": "fake" if settings.is_fake else settings.model,
        "judge_model": "fake" if settings.is_fake else judge_settings.model,
        "topics": MANUAL_TOPICS + GENERAL_TOPICS[: args.general_topics],
        "generated_questions": len(questions),
        "by_origin": {o: sum(q.origin == o for q in questions) for o in ("manual", "general")},
        "judged": len(judged),
        "judge_ok_share": round(sum(v.ok for v in judged) / len(judged), 3) if judged else None,
        "judge_rejected": [
            {"question": q.text, "reason": v.reason} for q, v in zip(questions, verdicts) if v is not None and not v.ok
        ],
        "manual_check_csv": str(csv_path.relative_to(ROOT)) if csv_path.is_relative_to(ROOT) else str(csv_path),
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()
    (args.out / f"questions_{stamp}{suffix}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
