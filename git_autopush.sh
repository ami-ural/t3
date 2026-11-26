#!/bin/bash
# git_autopush.sh — авто-фиксация сессии: если есть изменения (gitignore уважается) —
# коммит "auto:" и пуш на origin. Дёргается cron'ом сессии каждые 30 минут.
cd /Users/roman/проекты/t3 || exit 1
git add -A 2>/dev/null
git diff --cached --quiet && exit 0
git commit -q -m "auto: сессия $(date +%d.%m-%H:%M)" && git push -q origin main 2>&1 | tail -1
