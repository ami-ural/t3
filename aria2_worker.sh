#!/bin/bash
# aria2_worker.sh G (G=0..3) — воркер группы файлов librusec: NN, где NN%4==G.
# 4 воркера = 4 параллельных файла (пер-IP лимит зеркала ~1МБ/с; счётчики процессов
# не используем — подвели, см. журнал 25.11). Докачка: -c + .aria2-контрол.
cd /Users/roman/проекты/t3/data/librusec || exit 1
DL="https://hf-mirror.com/datasets/IlyaGusev/librusec/resolve/main"
mkdir -p /Users/roman/проекты/t3/logs/aria2
for n in $(seq "$1" 4 19); do
  i=$(printf "%02d" $n)
  [ -f "$i.jsonl.zst" ] && [ ! -f "$i.jsonl.zst.aria2" ] && continue
  aria2c -x8 -s8 -c --summary-interval=120 --console-log-level=warn \
    -o "$i.jsonl.zst" -l "/Users/roman/проекты/t3/logs/aria2/$i.log" "$DL/$i.jsonl.zst"
done
echo "WORKER-$1-DONE"
