#!/bin/bash
# night_monitor.sh — ночной дежурный: раз в 5 мин пишет нагрузку/память/top-RSS в лог.
# КРИТЕРИИ ВНИМАНИЯ: free<18% или load>28 -> строка ATTENTION (гарнизон решает, тут только глаза).
cd /Users/roman/проекты/t3 || exit 1
while true; do
  [ -f STOP_MON ] && exit 0
  free_pct=$(memory_pressure | awk '/free percentage/{print $NF}' | tr -d '%')
  load=$(uptime | awk -F'load averages:' '{print $2}' | awk '{print $1}' | tr ',' '.')
  ts=$(date +%F_%H:%M)
  top=$(ps -Ao rss,comm -r | head -4 | tail -3 | awk '{printf "%s %.1fG ", $2, $1/2^20}')
  echo "$ts free=${free_pct}% load=${load} | $top" >> logs/night_monitor.log
  f=${free_pct%.*}
  l=${load%.*}
  if [ "$f" -lt 18 ] 2>/dev/null || [ "$l" -gt 28 ] 2>/dev/null; then
    echo "$ts ATTENTION free=${free_pct}% load=${load} — проверить гарнизон" >> logs/night_monitor.log
  fi
  sleep 300
done
