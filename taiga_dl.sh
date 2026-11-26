#!/bin/bash
# taiga_dl.sh — качалка зеркал Тайги с hf-mirror (cointegrated, stripped).
# Очередь по ценности: rest (новости/журналистика) -> proza (художка) -> stihi (поэзия).
cd /Users/roman/проекты/t3/data/taiga || exit 1
DL="https://hf-mirror.com/datasets/cointegrated"
mkdir -p rest proza stihi
dl_group() {  # $1=repo $2=destdir
  for _t in 1 2 3 4 5; do curl -sL --max-time 40 "$DL/$1/tree/main?recursive=true" && break; sleep 15; done | /Users/roman/Резонанс/.venv312/bin/python -c "
import sys, json
d = json.load(sys.stdin)
for x in d:
    if x.get('type') == 'file' and x['path'].endswith('.parquet'):
        print(x['path'])" | while read -r f; do
    out="$2/$(basename "$f")"
    [ -f "$out" ] && continue
    for try in 1 2 3 4 5; do
      curl -sL -C - --max-time 3600 -o "$out" "$DL/$1/resolve/main/$f" && break
      sleep 20
    done
    echo "готов: $out ($(du -h "$out" | cut -f1))" >> /Users/roman/проекты/t3/logs/taiga_dl.log
  done
}
dl_group taiga_stripped_rest rest
dl_group taiga_stripped_proza proza
dl_group taiga_stripped_stihi stihi
echo "TAIGA-DL-DONE" >> /Users/roman/проекты/t3/logs/taiga_dl.log
