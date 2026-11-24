#!/bin/bash
# Дежурство Т-3 prod: раз в 2ч -> медиана сек/loss последних 30 степов в x19_table
cd /Users/roman/проекты/t3
while true; do
  sleep 7200
  ps aux | grep -q "[t]rain_t3" || { echo "тренер не найден — дежурство стоп"; exit 0; }
  python3 << 'PYEOF'
import json, statistics, time
ev=[json.loads(l) for l in open('checkpoints/t3_prod/events.jsonl')]
today=[e for e in ev if e.get('event')=='step' and e.get('wall','').startswith(time.strftime('%F'))]
last=today[-30:]
if len(last)>=3:
    med=statistics.median(x['sec'] for x in last)
    rec={"t":time.strftime("%F %T"),"stage":"t3-prod-datum","median_sec":round(med,1),
         "tok_s":round(131072/med),"step":today[-1]['step'],"loss":today[-1]['loss'],
         "note":"prod-дежурство: медиана последних 30 степов сегодня"}
    open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
    print("datum записан:", rec["step"], rec["median_sec"], "с")
PYEOF
  git add manifest/x19_table.jsonl && git commit -q -m "x19: prod-дежурство"
done
