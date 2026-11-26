#!/bin/bash
# nightly_digest.sh — ночное пищеварение диалогов каркаса в память.
# Digest (agent_core) -> corpus_add/agent_experience_<дата>.jsonl ->
# ПОЛНАЯ пересборка store ru_agent (storage.py пишет store с нуля, "wb") ->
# индекс BM25 (index.py). Данные малы (тысячи док), пересборка — минуты.
set -e
cd /Users/roman/проекты/t3
PY=/Users/roman/Резонанс/.venv312/bin/python
TS=$(date +%Y%m%d-%H%M)
echo "=== nightly_digest $TS" >> logs/nightly_digest.log
$PY -c "import agent_core as A; print(A.Digest().run())" >> logs/nightly_digest.log 2>&1
cat data/corpus_add/agent_experience_*.jsonl > /tmp/agent_exp_all.jsonl 2>/dev/null || true
N=$(wc -l < /tmp/agent_exp_all.jsonl 2>/dev/null | tr -d ' '); N=${N:-0}
echo "опыт всего: $N записей" >> logs/nightly_digest.log
if [ "$N" -gt 0 ]; then
  $PY storage.py --in /tmp/agent_exp_all.jsonl --out data/store/ru_agent >> logs/nightly_digest.log 2>&1
  $PY index.py --store data/store/ru_agent >> logs/nightly_digest.log 2>&1
  echo "ru_agent обновлён и проиндексирован" >> logs/nightly_digest.log
else
  echo "пусто — store не трогаем" >> logs/nightly_digest.log
fi
