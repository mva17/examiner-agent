#!/usr/bin/env bash
# Собирает Экзаменатора в структуре общего репозитория mephilaborant (ничего никуда не отправляет).
#   bash scripts/pack_for_team.sh [папка_вывода]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/var/pack}"
rm -rf "$OUT/examiner" && mkdir -p "$OUT/examiner/src/app/agents" "$OUT/examiner/data"
cd "$OUT/examiner"
cp -r "$ROOT/examiner" src/app/agents/examiner
cp -r "$ROOT/data/manuals" data/manuals_demo
find . -name __pycache__ -prune -exec rm -rf {} +
cd "$OUT" && rm -f examiner.zip && python3 -m zipfile -c examiner.zip examiner/
echo "$OUT/examiner.zip"
