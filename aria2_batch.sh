#!/bin/bash
# aria2_batch.sh — посекционная качка librusec с hf-mirror, до 4 файлов параллельно.
# Пер-IP лимит зеркала ~1 МБ/с (замер 25.11: 1 файл 0.86, 3 файла 1.06 МБ/с);
# xet-протокол hf.co мёртв (~6 КБ/с без токена). Ожидание: ~18-24 ч на 75 ГБ.
cd /Users/roman/проекты/t3/data/librusec || exit 1
DL="https://hf-mirror.com/datasets/IlyaGusev/librusec/resolve/main"
mkdir -p /Users/roman/проекты/t3/logs/aria2
for i in $(seq -w 0 22); do
  [ -f "$i.jsonl.zst" ] && [ ! -f "$i.jsonl.zst.aria2" ] && continue
  while [ "$(pgrep -c -x aria2c)" -ge 4 ]; do sleep 20; done
  nohup aria2c -x8 -s8 -c --summary-interval=120 --console-log-level=warn \
    -o "$i.jsonl.zst" -l "/Users/roman/проекты/t3/logs/aria2/$i.log" \
    "$DL/$i.jsonl.zst" >/dev/null 2>&1 &
  sleep 3
done
wait
echo "LIBRUSEC-ARIA2-ALL-DONE"
du -sh /Users/roman/проекты/t3/data/librusec
