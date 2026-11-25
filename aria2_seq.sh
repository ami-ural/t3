#!/bin/bash
# aria2_seq.sh — ПОСЛЕДОВАТЕЛЬНАЯ качка librusec, один файл за раз 00->19 (решение
# заказчика 25.11 ~21:30; цена ~-20% скорости vs 4 параллельных — зеркало душит по IP).
# Докачка частичных через -c + .aria2-контрол. Файлы 20 (00-19), не 23.
cd /Users/roman/проекты/t3/data/librusec || exit 1
DL="https://hf-mirror.com/datasets/IlyaGusev/librusec/resolve/main"
mkdir -p /Users/roman/проекты/t3/logs/aria2
for n in $(seq -w 0 19); do
  [ -f "$n.jsonl.zst" ] && [ ! -f "$n.jsonl.zst.aria2" ] && continue
  aria2c -x8 -s8 -c --interface=en0 --summary-interval=120 --console-log-level=warn \
    -o "$n.jsonl.zst" -l "/Users/roman/проекты/t3/logs/aria2/$n.log" "$DL/$n.jsonl.zst"
done
echo "SEQ-DONE"
