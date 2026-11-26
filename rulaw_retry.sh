#!/bin/bash
# rulaw_retry.sh — медленный дожим z01: раз в 30 мин, до 10 попыток, только если не вырос.
cd /Users/roman/проекты/t3/data/rulaw
for i in $(seq 1 10); do
  S0=$(stat -f%z corpus_xml_full.z01)
  curl -sL -C - --max-time 2400 -o corpus_xml_full.z01 "https://storage.yandexcloud.net/rulawtexts/corpus_xml_full.z01"
  S1=$(stat -f%z corpus_xml_full.z01)
  echo "$(date +%H:%M) попытка $i: $S0 -> $S1" >> /Users/roman/проекты/t3/logs/rulaw_retry.log
  [ "$S1" -ge 838860800 ] && { echo "$(date +%H:%M) Z01 ГОТОВ" >> /Users/roman/проекты/t3/logs/rulaw_retry.log; exit 0; }
  sleep 1800
done
