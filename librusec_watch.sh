#!/bin/bash
# librusec_watch.sh — сторож качки librusec: каждые 10 мин убеждается, что живы 4 воркера
# (по одному на группу), пока не готовы все 20 файлов. Воркеры идемпотентны (пропускают
# готовые, -c докачивает частичные), повторный запуск группы безопасен.
# ВЫКЛЮЧАТЕЛЬ: файл /Users/roman/проекты/t3/STOP_DL (как STOP_SUP у супервизора).
cd /Users/roman/проекты/t3 || exit 1
while true; do
  [ -f STOP_DL ] && { echo "$(date +%F_%T) STOP_DL — сторож снят с поста"; exit 0; }
  left=0
  for n in $(seq -w 0 19); do
    [ -f "data/librusec/$n.jsonl.zst" ] && [ ! -f "data/librusec/$n.jsonl.zst.aria2" ] || left=$((left+1))
  done
  if [ "$left" -eq 0 ]; then
    bash librusec_verify.sh
    echo "$(date +%F_%T) ВСЕ 20 ФАЙЛОВ НА ДИСКЕ, сверка пройдена — сторож снят с поста"
    exit 0
  fi
  for g in 0 1 2 3; do
    pgrep -f "aria2_worker.sh $g" >/dev/null || { nohup bash aria2_worker.sh $g >> logs/aria2_worker_$g.log 2>&1 & echo "$(date +%F_%T) поднят воркер $g"; }
  done
  sleep 600
done
