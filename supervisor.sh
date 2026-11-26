#!/bin/bash
# Супервизор Т-3 v2: рестарт только после ПОЛНОЙ выгрузки памяти; выключатели PAUSE/STOP_SUP.
cd /Users/roman/проекты/t3
PY=/Users/roman/Резонанс/.venv312/bin/python
fails=0
last=0
while true; do
  sleep 120
  [ -f STOP_SUP ] && { echo "$(date '+%F %T') STOP_SUP — супервизор снят с поста" >> logs/supervisor.log; exit 0; }
  [ -f PAUSE ] && continue
  pgrep -f "Python src/train_t3" >/dev/null && { fails=0; continue; }
  # тренер мёртв: ждём полной выгрузки памяти умершего (зомби-пул, компрессор)
  sleep 150
  ok=0
  for chk in 1 2; do
    F=$(memory_pressure | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'); F=${F:-0}
    [ "$F" -ge 55 ] && ok=$((ok+1))
    sleep 45
  done
  if [ "$ok" -lt 2 ]; then
    echo "$(date '+%F %T') память не освободилась (free-проверки=$ok) — жду цикл" >> logs/supervisor.log
    continue
  fi
  now=$(date +%s)
  [ $((now - last)) -lt 600 ] && { echo "$(date '+%F %T') <10 мин от попытки — жду" >> logs/supervisor.log; continue; }
  last=$now
  fails=$((fails+1))
  [ "$fails" -gt 2 ] && { echo "$(date '+%F %T') 2 неудачи — сдаюсь, нужен человек" >> logs/supervisor.log; exit 1; }
  pgrep -f "Python src/train_t3" >/dev/null && { echo "$(date '+%F %T') гонка: тренер появился во время проверок — пропуск" >> logs/supervisor.log; fails=$((fails-1)); continue; }
  echo "$(date '+%F %T') рестарт #$fails (free=${F}%)" >> logs/supervisor.log
  nohup caffeinate -dims $PY src/train_t3.py --config manifest/t3_prod.json --steps 22888 --muon --muon-lr 0.02 --resume --ckpt-every 25 >> logs/t3_prod2.log 2>&1 < /dev/null & disown
done
