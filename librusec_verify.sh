#!/bin/bash
# librusec_verify.sh — сверка sha256 готовых файлов с эталоном (LFS-указатели HF).
# Битый файл: переименовывается в .bad (воркер докачает заново при следующем проходе).
cd /Users/roman/проекты/t3/data/librusec || exit 1
ok=0; bad=0
for n in $(seq -w 0 19); do
  f="$n.jsonl.zst"
  [ -f "$f.aria2" ] && continue
  [ -f "$f" ] || { echo "ОТСУТСТВУЕТ $f"; bad=$((bad+1)); continue; }
  want=$(grep "^$f " SHA256SUMS | awk '{print $2}')
  got=$(shasum -a 256 "$f" | awk '{print $1}')
  if [ "$want" = "$got" ]; then ok=$((ok+1)); else echo "БИТЫЙ $f ($got != $want)"; mv "$f" "$f.bad"; rm -f "$f.aria2"; bad=$((bad+1)); fi
done
echo "целых: $ok, проблем: $bad"
