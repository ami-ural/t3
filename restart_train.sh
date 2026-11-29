#!/bin/bash
# Атомарный перезапуск тренера: стоп -> проверка что мертв -> старт.
# Не стартует новый процесс, пока старый жив (защита от двойного тренера).
cd "$(dirname "$0")"

./stop_train.sh || { echo "АВАРИЯ: стоп не удался, старт НЕ выполняю"; exit 1; }

sleep 2
if pgrep -f "train_t3.py --config" > /dev/null; then
    echo "АВАРИЯ: процесс тренера всё ещё жив после стопа, старт НЕ выполняю"
    pgrep -fl "train_t3.py --config"
    exit 1
fi

./start_train.sh
