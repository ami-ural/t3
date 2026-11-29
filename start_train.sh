#!/bin/bash
# Старт обучения Т-3 с продолжением (resume). Работает без интернета.
# Использование: ./start_train.sh   (из любого каталога)
cd "$(dirname "$0")"

if pgrep -f "train_t3.py --config manifest/t3_v2.json" > /dev/null; then
    echo "тренер УЖЕ работает, pid: $(pgrep -f 'train_t3.py --config manifest/t3_v2.json' | tr '\n' ' ')"
    exit 0
fi

mkdir -p logs
nohup caffeinate -dims /Users/roman/Резонанс/.venv312/bin/python src/train_t3.py \
    --config manifest/t3_v2.json \
    --steps 22888 \
    --muon --muon-lr 0.02 \
    --resume \
    --ckpt-every 25 \
    > logs/t3_v2.log 2>&1 &

echo $! > logs/train.pid
sleep 3
if pgrep -f "train_t3.py --config manifest/t3_v2.json" > /dev/null; then
    echo "тренер ЗАПУЩЕН, pid $(cat logs/train.pid), лог: logs/t3_v2.log"
    tail -2 logs/t3_v2.log
else
    echo "ОШИБКА: процесс не поднялся, смотри logs/t3_v2.log"
    exit 1
fi
