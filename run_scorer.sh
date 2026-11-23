#!/bin/bash
cd /Users/roman/проекты/t3
PY=/Users/roman/Резонанс/.venv312/bin/python
# 1) дообучение скорера: 600 шагов x 65536 ток = 39M токенов (~1.8ч)
nohup $PY proxy_fold.py --arm direct --steps 600 --outdir checkpoints/scorer --save-to checkpoints/scorer/model.npz >> logs/scorer_train.log 2>&1 & disown
while pgrep -f "proxy_fold.py --arm direct" >/dev/null; do sleep 30; done
tail -2 logs/scorer_train.log | grep -q "сохранены" || { echo "CRASH: скорер не обучился"; exit 1; }
echo "=== скорер готов, старт скоринга 3.5 млрд"
nohup $PY proxy_fold.py --arm direct --steps 1 --outdir checkpoints/scorer --mode score --init checkpoints/scorer/model.npz --score-out data/shards/scores.bf16 --score-tokens 3.5e9 >> logs/scorer_run.log 2>&1 & disown
while pgrep -f "mode score" >/dev/null; do
  sleep 60
  S=$(memory_pressure | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'); F=$(memory_pressure | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*')
  [ "$F" -lt 8 ] && { pkill -9 -f "mode score"; echo "CRASH: память free=$F"; exit 1; }
done
echo "=== СКОРИНГ ЗАВЕРШЁН $(date '+%F %T')" ; ls -la data/shards/scores.bf16
