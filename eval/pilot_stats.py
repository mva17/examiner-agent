"""Метрики пилота из журнала сессий (JOURNAL_DB) и кнопок «полезно / нет» (FEEDBACK_LOG).

    python -m eval.pilot_stats              # печать + eval/results/pilot_<дата>.json

Что считается:
  * сессии, студенты, доля доведённых до итога;
  * длительность сессии и время ответа агента (медиана, p95), вызовы модели и токены на сессию;
  * «пробный допуск» до и после тренировки: для каждого студента и работы берётся первый пробный
    допуск и последний пробный допуск, перед которым была хотя бы одна тренировка по той же работе;
  * доля «полезно» по кнопкам в чате (цель команды ≥ 80 %).

Ничего не досчитывается «на глаз»: если данных нет, метрика = None.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from examiner.config import ROOT, get_settings
from examiner.journal import SessionJournal

from .feedback_stats import stats as feedback_stats


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
    return round(values[idx], 3)


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def _key(s: dict) -> str:
    return s.get("work") or s.get("topic") or "?"


def trial_pairs(sessions: list[dict]) -> list[dict]:
    """Пары «пробный допуск до → после тренировки» по студенту и работе."""
    pairs = []
    by_user: dict[tuple[str, str], list[dict]] = {}
    for s in sorted(sessions, key=lambda r: r["started"]):
        by_user.setdefault((s["user_id"], _key(s)), []).append(s)
    for (user, work), items in by_user.items():
        trials = [s for s in items if s["mode"] == "trial" and s["status"] == "finished" and s["total"]]
        if len(trials) < 2:
            continue
        first = trials[0]
        after = None
        for t in trials[1:]:
            trained = any(
                s["mode"] == "train" and first["started"] < s["started"] < t["started"] for s in items
            )
            if trained:
                after = t
        if after is None:
            continue
        before_share = first["score"] / first["total"]
        after_share = after["score"] / after["total"]
        pairs.append(
            {
                "user_id": user,
                "work": work,
                "before": round(before_share, 3),
                "after": round(after_share, 3),
                "delta": round(after_share - before_share, 3),
            }
        )
    return pairs


def pilot_stats(journal: SessionJournal, feedback_log: Path) -> dict:
    sessions = journal.sessions()
    turns = journal.turns()
    finished = [s for s in sessions if s["status"] == "finished"]
    durations = [s["finished"] - s["started"] for s in finished if s["finished"]]
    agent_times = [t["elapsed_s"] for t in turns]
    answer_times = [t["elapsed_s"] for t in turns if t["kind"] == "answer"]
    pairs = trial_pairs(sessions)
    deltas = [p["delta"] for p in pairs]
    return {
        "sessions": len(sessions),
        "students": len({s["user_id"] for s in sessions}),
        "by_mode": {m: sum(1 for s in sessions if s["mode"] == m) for m in ("train", "trial")},
        "finished_share": round(len(finished) / len(sessions), 3) if sessions else None,
        "refused": sum(1 for s in sessions if s["status"] == "refused"),
        "errors": sum(1 for s in sessions if s["status"] == "error"),
        "session_minutes_median": round(_median(durations) / 60, 2) if durations else None,
        "agent_turn_s_median": _median(agent_times),
        "agent_turn_s_p95": _pct(agent_times, 0.95),
        "answer_grading_s_p95": _pct(answer_times, 0.95),
        "llm_calls_per_session_median": _median([s["llm_calls"] for s in finished]),
        "tokens_per_session_median": _median([s["tokens_in"] + s["tokens_out"] for s in finished]),
        "trial": {
            "pairs": len(pairs),
            "before_mean": round(statistics.mean(p["before"] for p in pairs), 3) if pairs else None,
            "after_mean": round(statistics.mean(p["after"] for p in pairs), 3) if pairs else None,
            "delta_mean": round(statistics.mean(deltas), 3) if deltas else None,
            "improved_share": round(sum(d > 0 for d in deltas) / len(deltas), 3) if deltas else None,
            "details": pairs,
        },
        "feedback": {k: v for k, v in feedback_stats(feedback_log).items() if k != "by_user"},
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--journal", type=Path, default=None, help="путь к JOURNAL_DB")
    parser.add_argument("--feedback", type=Path, default=None, help="путь к FEEDBACK_LOG")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    settings = get_settings()
    journal_path = args.journal or settings.journal_db
    if str(journal_path) != ":memory:" and not Path(journal_path).exists():
        print(f"Журнала {journal_path} нет: пилот ещё не проводился.", file=sys.stderr)
    result = pilot_stats(SessionJournal(journal_path), args.feedback or settings.feedback_log)
    result["journal"] = str(journal_path)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()
    if not args.no_save:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"pilot_{time.strftime('%Y%m%d_%H%M')}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Сохранено: {path}", file=sys.stderr)
    return result


if __name__ == "__main__":
    main()
