#!/bin/bash
# Остановка обучения Т-3. Работает без интернета.
# ВНИМАНИЕ: чекпоинт пишется каждые 25 шагов — при остановке теряется
# не более 24 шагов с момента последнего чекпоинта.
# Использование: ./stop_train.sh
cd "$(dirname "$0")"

PIDS=$(pgrep -f "train_t3.py --config manifest/t3_v2.json")
if [ -z "$PIDS" ]; then
    echo "тренер не работует"
    rm -f logs/train.pid
    exit 0
fi

echo "останавливаю: $PIDS"
kill $PIDS 2>/dev/null
for i in 1 2 3 4 5 6; do
    sleep 1
    pgrep -f "train_t3.py --config manifest/t3_v2.json" > /dev/null || break
done

if pgrep -f "train_t3.py --config manifest/t3_v2.json" > /dev/null; then
    echo "не остановился за 6 с — добиваю (SIGKILL)"
    pkill -9 -f "train_t3.py --config manifest/t3_v2.json"
    sleep 2
fi

# обёртка caffeinate тоже должна уйти
pkill -f "caffeinate -dims.*train_t3" 2>/dev/null
rm -f logs/train.pid

if pgrep -f "train_t3.py --config" > /dev/null; then
    echo "ВНИМАНИЕ: процесс всё ещё жив!"
    exit 1
else
    echo "тренер ОСТАНОВЛЕН"
fi
