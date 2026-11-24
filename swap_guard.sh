#!/bin/bash
# Сторож свопа: рост swapouts >60K страниц (960МБ) за 5 мин -> TERM тренеру (штатный сейв) + сигнал
cd /Users/roman/проекты/t3
S0=$(memory_pressure | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'); S0=${S0:-0}
while true; do
  sleep 300
  S1=$(memory_pressure | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'); S1=${S1:-$S0}
  D=$((S1 - S0)); S0=$S1
  F=$(memory_pressure | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'); F=${F:-50}
  if [ "$D" -gt 1500000 ] || [ "$F" -lt 12 ]; then
    { echo "$(date '+%F %T') ALERT: swap+$D free=${F}%"
      ps aux | sort -k6 -rn | head -8 | awk '{printf "  %s RSS=%dMB %s\n", $2, int($6/1024), substr($0, index($0,$11), 50)}'
    } >> logs/snapshots_guard.log
    pkill -TERM -f train_t3
    exit 0
  elif [ "$D" -gt 60000 ]; then
    { echo "$(date '+%F %T') SURGE(log-only): swap+$D free=${F}%"
      ps aux | sort -k6 -rn | head -5 | awk '{printf "  %s RSS=%dMB %s\n", $2, int($6/1024), substr($0, index($0,$11), 50)}'
    } >> logs/snapshots_guard.log
  fi
done
