#!/bin/bash
# Сторож свопа: рост swapouts >60K страниц (960МБ) за 5 мин -> TERM тренеру (штатный сейв) + сигнал
cd /Users/roman/проекты/t3
S0=$(memory_pressure | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'); S0=${S0:-0}
while true; do
  sleep 300
  S1=$(memory_pressure | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'); S1=${S1:-$S0}
  D=$((S1 - S0)); S0=$S1
  F=$(memory_pressure | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'); F=${F:-50}
  if [ "$D" -gt 60000 ] || [ "$F" -lt 8 ]; then
    echo "$(date '+%F %T') ALERT: swap+$D free=${F}% -> TERM тренеру" >> logs/swap_guard.log
    pkill -TERM -f train_t3
    exit 0
  fi
done
