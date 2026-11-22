#!/bin/bash
# Очередь проб: mb1+no-ckpt, mb3+cksel2, mb4+cksel2, annealing-λ
# Сторожа на каждой пробе: память (free% < 3 -> kill), смерть процесса, 0 шагов за 12 мин, перебор 75 мин.
cd /Users/roman/проекты/t3 || exit 1
PY=/Users/roman/Резонанс/.venv312/bin/python
BASECFG=manifest/probe_cksel.json

mem_free() { memory_pressure 2>/dev/null | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'; }

run_probe() {  # $1=name $2=steps $3=patch(json) $4=tokens_per_step
  local NAME=$1 STEPS=$2 PATCH=$3 TPS=$4
  local CFG=manifest/queue_$NAME.json OUTD=checkpoints/queue_$NAME LOGF=logs/queue_$NAME.log
  python3 - << EOF
import json
c = json.load(open('$BASECFG'))
$PATCH
c['outdir'] = '$PWD/$OUTD'
json.dump(c, open('$CFG','w'), ensure_ascii=False, indent=1)
EOF
  echo "=== [$NAME] старт $(date '+%F %T') конфиг: $PATCH"
  T3_PROF=0 nohup $PY src/train_t3.py --config $CFG --steps $STEPS >> $LOGF 2>&1 &
  local PID=$!; disown
  echo $PID > probe.pid
  local START=$(date +%s) KILLED=""
  while true; do
    sleep 30
    local MF=$(mem_free); MF=${MF:-50}
    if [ "$MF" -lt 3 ]; then kill -9 $PID 2>/dev/null; KILLED="память задыхалась (free ${MF}%)"; break; fi
    if ! ps -p $PID >/dev/null 2>&1; then break; fi
    local EL=$(( $(date +%s) - START ))
    local N=$(python3 -c "
import json
try: print(sum(1 for l in open('$OUTD/events.jsonl') if (lambda e: e.get('event')=='step' and 'sec' in e)(json.loads(l))))
except Exception: print(0)" 2>/dev/null); N=${N:-0}
    if [ "$N" -eq 0 ] && [ "$EL" -gt 720 ]; then kill -9 $PID 2>/dev/null; KILLED="0 шагов за 12 мин"; break; fi
    if [ "$EL" -gt 4500 ]; then kill -9 $PID 2>/dev/null; KILLED="перебор 75 мин"; break; fi
    if [ "$N" -ge "$STEPS" ]; then wait $PID 2>/dev/null; break; fi
  done
  sleep 3
  # вердикт
  python3 << EOF
import json, statistics, time
try:
    ev=[json.loads(l) for l in open('$OUTD/events.jsonl')]
    st=[e for e in ev if e.get('event')=='step' and 'sec' in e and e['step']>1]
except Exception:
    st=[]
kill_note = "${KILLED:-}"
tok_s = round($TPS/statistics.median([x['sec'] for x in st[-10:]])) if len(st)>=3 else None
med = round(statistics.median([x['sec'] for x in st[-10:]]),1) if len(st)>=3 else None
rec={"t":time.strftime("%F %T"),"stage":"queue-$NAME","median_sec":med,"tok_s":tok_s,
     "step":st[-1]['step'] if st else 0,"loss":st[-1].get('loss') if st else None,
     "note":("ОТРИЦАТЕЛЬНЫЙ/аборт: "+kill_note if kill_note else
             f"vs база 222.4с/589ток (probe3 cksel2); токенов/шаг $TPS")}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print(f"[$NAME] median={med}s tok_s={tok_s} steps={len(st)} kill='{kill_note}'")
EOF
  git add manifest/x19_table.jsonl && git commit -q -m "x19: очередь $NAME"
  echo "=== [$NAME] финиш $(date '+%F %T')"
}

# --- очередь ---
run_probe mb1nc 12 "c.update(microbs=1, nacc=32); c['ckpt_every_layer']=9999" 131072
run_probe mb3c  12 "c.update(microbs=3, nacc=11)" 135168
run_probe mb4c  12 "c.update(microbs=4, nacc=8)" 131072

# annealing: 40 шагов, λ:0->1 к шагу 30; сравнение с probe3 (λ=1) на совпадающих шагах
CFG=manifest/queue_anneal.json; OUTD=checkpoints/queue_anneal; LOGF=logs/queue_anneal.log
python3 - << EOF
import json
c = json.load(open('$BASECFG'))
c['quant_anneal_frac'] = 0.75
c['outdir'] = '$PWD/$OUTD'
json.dump(c, open('$CFG','w'), ensure_ascii=False, indent=1)
EOF
echo "=== [anneal] старт $(date '+%F %T') λ:0->1 к шагу 30, cosine 40"
T3_PROF=0 nohup $PY src/train_t3.py --config $CFG --steps 40 >> $LOGF 2>&1 &
PID=$!; disown; echo $PID > probe.pid
START=$(date +%s) KILLED=""
while true; do
  sleep 30
  MF=$(mem_free); MF=${MF:-50}
  if [ "$MF" -lt 3 ]; then kill -9 $PID 2>/dev/null; KILLED="память задыхалась (free ${MF}%)"; break; fi
  if ! ps -p $PID >/dev/null 2>&1; then break; fi
  EL=$(( $(date +%s) - START ))
  N=$(python3 -c "
import json
try: print(sum(1 for l in open('$OUTD/events.jsonl') if (lambda e: e.get('event')=='step' and 'sec' in e)(json.loads(l))))
except Exception: print(0)" 2>/dev/null); N=${N:-0}
  if [ "$N" -eq 0 ] && [ "$EL" -gt 720 ]; then kill -9 $PID 2>/dev/null; KILLED="0 шагов за 12 мин"; break; fi
  if [ "$EL" -gt 13500 ]; then kill -9 $PID 2>/dev/null; KILLED="перебор 3.75ч"; break; fi
  if [ "$N" -ge 40 ]; then wait $PID 2>/dev/null; break; fi
done
sleep 3
python3 << 'EOF'
import json, time
try:
    an=[e for e in (json.loads(l) for l in open('checkpoints/queue_anneal/events.jsonl')) if e.get('event')=='step' and 'sec' in e]
    p3=[e for e in (json.loads(l) for l in open('checkpoints/probe_cksel/events.jsonl')) if e.get('event')=='step' and 'sec' in e]
except Exception:
    an=[]
cmp_rows=[]
for a in an[:13]:
    m=[p for p in p3 if p['step']==a['step']]
    if m: cmp_rows.append((a['step'], a['loss'], m[0]['loss'], round(m[0]['loss']-a['loss'],3)))
best = min((r[3] for r in cmp_rows), default=None)
rec={"t":time.strftime("%F %T"),"stage":"queue-anneal",
     "step":an[-1]['step'] if an else 0,"loss":an[-1].get('loss') if an else None,
     "note":"annealing λ 0->1 (75%): сравнение loss с probe3 (λ=1) на шагах 1-13: "+
            "; ".join(f"ш{st}: anneal {la} vs λ1 {l3} (Δ{d})" for st,la,l3,d in cmp_rows)+
            (f". Итог: anneal легче ранней фазы на max Δ={best} — вердикт по планке позже (Muon-окно)" if best is not None else ". Данных мало.")}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print("[anneal] сравнение записано, Δmax:", best)
EOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: очередь anneal λ 0→1"
echo "=== ОЧЕРЕДЬ ЗАВЕРШЕНА $(date '+%F %T')"
