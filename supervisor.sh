#!/bin/bash
# Супервизор Т-3: если тренер умер и нет флага паузы и память свободна -> авто-ресюм.
cd /Users/roman/проекты/t3
PY=/Users/roman/Резонанс/.venv312/bin/python
fails=0
while true; do
  sleep 120
  [ -f PAUSE ] && continue
  pgrep -f "train_t3.py" >/dev/null && { fails=0; continue; }
  fails=$((fails+1))
  [ "$fails" -gt 6 ] && { echo "$(date '+%F %T') 6 попыток — сдаюсь, нужен человек" >> logs/supervisor.log; exit 1; }
  F=$(memory_pressure | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'); F=${F:-50}
  [ "$F" -lt 45 ] && { echo "$(date '+%F %T') free=$F% — жду освобождения" >> logs/supervisor.log; continue; }
  echo "$(date '+%F %T') рестарт #$fails (free=$F%)" >> logs/supervisor.log
  nohup caffeinate -dims $PY src/train_t3.py --config manifest/t3_prod.json --steps 22888 --muon --muon-lr 0.02 --resume --ckpt-every 25 >> logs/t3_prod2.log 2>&1 < /dev/null & disown
done
