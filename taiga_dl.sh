#!/bin/bash
# taiga_dl.sh v2 — качалка Тайги по фиксированным спискам (без API в рантайме).
cd /Users/roman/проекты/t3/data/taiga || exit 1
DL="https://hf-mirror.com/datasets/cointegrated"
mkdir -p rest proza stihi
for grp in rest proza stihi; do
  repo="taiga_stripped_$grp"
  while read -r f; do
    [ -z "$f" ] && continue
    out="$grp/$(basename "$f")"
    [ -f "$out" ] && continue
    for try in 1 2 3 4 5; do
      curl -sL -C - --max-time 3600 -o "$out" "$DL/$repo/resolve/main/$f" && break
      sleep 20
    done
    echo "$(date +%H:%M) готов: $out ($(du -h "$out" | cut -f1))" >> /Users/roman/проекты/t3/logs/taiga_dl.log
  done < "$grp.list"
done
echo "$(date +%H:%M) TAIGA-DL-DONE" >> /Users/roman/проекты/t3/logs/taiga_dl.log
