#!/bin/bash
# librusec_watch.sh — сторож ПОСЛЕДОВАТЕЛЬНОЙ качки: поднимает aria2_seq.sh, если умер,
# пока не готовы все 20 файлов. Выключатели: STOP_DL (сторож) — как STOP_SUP у супервизора.
cd /Users/roman/проекты/t3 || exit 1
while true; do
  [ -f STOP_DL ] && { echo "$(date +%F_%T) STOP_DL — сторож снят"; exit 0; }
  left=0
  for n in $(seq -w 0 19); do
    [ -f "data/librusec/$n.jsonl.zst" ] && [ ! -f "data/librusec/$n.jsonl.zst.aria2" ] || left=$((left+1))
  done
  if [ "$left" -eq 0 ]; then
    bash librusec_verify.sh
    echo "$(date +%F_%T) ВСЕ 20 ФАЙЛОВ НА ДИСКЕ, сверка пройдена — сторож снят"
    exit 0
  fi
  pgrep -f "bash aria2_seq.sh" >/dev/null || { nohup bash aria2_seq.sh >> logs/aria2_seq.log 2>&1 & echo "$(date +%F_%T) поднят seq-качальщик"; }
  sleep 600
done
