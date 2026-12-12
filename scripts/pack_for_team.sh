#!/usr/bin/env bash
# Собирает Экзаменатора в структуре общего репозитория mephilaborant (ничего никуда не отправляет).
#   bash scripts/pack_for_team.sh [папка_вывода]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/var/pack}"
rm -rf "$OUT/examiner_for_team" && mkdir -p "$OUT/examiner_for_team/src/app/agents" "$OUT/examiner_for_team/data"
cd "$OUT/examiner_for_team"
cp -r "$ROOT/examiner" src/app/agents/examiner
cp -r "$ROOT/data/manuals" data/manuals_demo
find . -name __pycache__ -prune -exec rm -rf {} +
cp "$ROOT/docs/EXAMINER_FOR_TEAM.md" EXAMINER.md
cd "$OUT" && rm -f examiner_for_team.zip && python3 -m zipfile -c examiner_for_team.zip examiner_for_team/
echo "$OUT/examiner_for_team.zip"
