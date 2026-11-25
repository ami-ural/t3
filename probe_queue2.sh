#!/bin/bash
# Очередь v2 (ранние вердикты): mb3+cksel2 -> mb4+cksel2 -> annealing-λ
cd /Users/roman/проекты/t3 || exit 1
PY=/Users/roman/Резонанс/.venv312/bin/python
BASECFG=manifest/probe_cksel.json

mem_free() { memory_pressure 2>/dev/null | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'; }
nsteps() { python3 -c "
import json
try: print(sum(1 for l in open('$1/events.jsonl') if (lambda e: e.get('event')=='step' and 'sec' in e)(json.loads(l))))
except Exception: print(0)" 2>/dev/null; }

run_mb() { # $1=name $2=patch $3=tokens_per_step
  local NAME=$1 TPS=$3
  local CFG=manifest/q2_$NAME.json OUTD=checkpoints/q2_$NAME LOGF=logs/q2_$NAME.log
  python3 - << EOF
import json
c = json.load(open('$BASECFG'))
$2
c['outdir'] = '$PWD/$OUTD'
json.dump(c, open('$CFG','w'), ensure_ascii=False, indent=1)
EOF
  echo "=== [$NAME] старт $(date '+%F %T')"
  nohup $PY src/train_t3.py --config $CFG --steps 7 >> $LOGF 2>&1 &
  local PID=$!; disown; echo $PID > probe.pid
  local START=$(date +%s) KILLED="" EARLY=""
  local LASTN=0
  while true; do
    sleep 30
    local MF=$(mem_free); MF=${MF:-50}
    if [ "$MF" -lt 3 ]; then kill -9 $PID 2>/dev/null; KILLED="память задыхалась (free ${MF}%)"; break; fi
    ps -p $PID >/dev/null 2>&1 || break
    local EL=$(( $(date +%s) - START ))
    local N=$(nsteps $OUTD); N=${N:-0}
    if [ "$N" -eq 0 ] && [ "$EL" -gt 720 ]; then kill -9 $PID 2>/dev/null; KILLED="0 шагов за 12 мин"; break; fi
    if [ "$EL" -gt 4500 ]; then kill -9 $PID 2>/dev/null; KILLED="перебор 75 мин"; break; fi
    # ранний вердикт: с шага 5 если нет >×1.02 к базе 589 ток/с
    if [ "$N" -ge 5 ] && [ "$N" -gt "$LASTN" ]; then
      LASTN=$N
      local TOK=$(python3 -c "
import json,statistics
st=[json.loads(l) for l in open('$OUTD/events.jsonl') if json.loads(l).get('event')=='step' and 'sec' in json.loads(l) and json.loads(l)['step']>1]
print(round($TPS/statistics.median([x['sec'] for x in st[-6:]]))) if len(st)>=3 else print(0)" 2>/dev/null)
      echo "[$NAME] шаг $N: $TOK ток/с"
      if [ "${TOK:-0}" -le 600 ]; then kill -9 $PID 2>/dev/null; EARLY="досрочно на шаге $N: $TOK ток/с <= 600 (нет выигрыша)"; break; fi
    fi
    [ "$N" -ge 7 ] && { wait $PID 2>/dev/null; break; }
  done
  sleep 3
  python3 << EOF
import json, statistics, time
try:
    st=[json.loads(l) for l in open('$OUTD/events.jsonl') if json.loads(l).get('event')=='step' and 'sec' in json.loads(l) and json.loads(l)['step']>1]
except Exception:
    st=[]
med = round(statistics.median([x['sec'] for x in st[-6:]]),1) if len(st)>=3 else None
tok = round($TPS/statistics.median([x['sec'] for x in st[-6:]])) if len(st)>=3 else None
note = ("ОТРИЦАТЕЛЬНЫЙ/аборт: ${KILLED}${EARLY}" if ("${KILLED}${EARLY}") else
        (f"vs база 222.4с/589 (probe3); {'ПЛЮС' if tok and tok>600 else 'нейтрально'}"))
rec={"t":time.strftime("%F %T"),"stage":"q2-$NAME","median_sec":med,"tok_s":tok,
     "step":st[-1]['step'] if st else 0,"loss":st[-1].get('loss') if st else None,"note":note}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print(f"[$NAME] verdict: {med}s {tok}tok/s {note}")
EOF
  git add manifest/x19_table.jsonl && git commit -q -m "x19: q2 $NAME"
}

run_mb mb3c "c.update(microbs=3, nacc=11)" 135168
run_mb mb4c "c.update(microbs=4, nacc=8)" 131072

# anneal: 13 шагов максимум, сравнение с probe3; при Δ<0.15 к шагу 8 — стоп
CFG=manifest/q2_anneal.json; OUTD=checkpoints/q2_anneal; LOGF=logs/q2_anneal.log
python3 - << EOF
import json
c = json.load(open('$BASECFG'))
c['quant_anneal_frac'] = 0.75
c['outdir'] = '$PWD/$OUTD'
json.dump(c, open('$CFG','w'), ensure_ascii=False, indent=1)
EOF
echo "=== [anneal] старт $(date '+%F %T')"
nohup $PY src/train_t3.py --config $CFG --steps 40 >> $LOGF 2>&1 &
PID=$!; disown; echo $PID > probe.pid
START=$(date +%s) KILLED="" EARLY="" LASTN=0
while true; do
  sleep 30
  MF=$(mem_free); MF=${MF:-50}
  if [ "$MF" -lt 3 ]; then kill -9 $PID 2>/dev/null; KILLED="память задыхалась"; break; fi
  ps -p $PID >/dev/null 2>&1 || break
  EL=$(( $(date +%s) - START ))
  N=$(nsteps $OUTD); N=${N:-0}
  if [ "$N" -eq 0 ] && [ "$EL" -gt 720 ]; then kill -9 $PID 2>/dev/null; KILLED="0 шагов за 12 мин"; break; fi
  if [ "$EL" -gt 5400 ]; then kill -9 $PID 2>/dev/null; KILLED="перебор 90 мин"; break; fi
  if [ "$N" -ge 8 ] && [ "$N" -gt "$LASTN" ]; then
    LASTN=$N
    DMAX=$(python3 -c "
import json
an={e['step']:e['loss'] for e in (json.loads(l) for l in open('$OUTD/events.jsonl')) if e.get('event')=='step'}
p3={e['step']:e['loss'] for e in (json.loads(l) for l in open('checkpoints/probe_cksel/events.jsonl')) if e.get('event')=='step'}
ds=[round(p3[s]-an[s],3) for s in an if s in p3]
print(max(ds) if ds else -1)" 2>/dev/null)
    echo "[anneal] шаг $N: Δmax=${DMAX}"
    if [ -n "$DMAX" ] && [ "$(python3 -c "print(1 if $DMAX < 0.15 else 0)" 2>/dev/null)" = "1" ]; then kill -9 $PID 2>/dev/null; EARLY="досрочно на шаге $N: Δmax=$DMAX < 0.15 (эффекта нет)"; break; fi
  fi
  [ "$N" -ge 13 ] && { kill -9 $PID 2>/dev/null; break; }
done
sleep 3
python3 << EOF
import json, time
try:
    an={e['step']:e['loss'] for e in (json.loads(l) for l in open('$OUTD/events.jsonl')) if e.get('event')=='step'}
    p3={e['step']:e['loss'] for e in (json.loads(l) for l in open('checkpoints/probe_cksel/events.jsonl')) if e.get('event')=='step'}
except Exception:
    an={}
rows=[(s,an[s],p3[s],round(p3[s]-an[s],3)) for s in sorted(an) if s in p3]
best=max((r[3] for r in rows), default=None)
note=("ОТРИЦАТЕЛЬНЫЙ/аборт: ${KILLED}${EARLY}" if ("${KILLED}${EARLY}") else
      "; ".join(f"ш{s}:{la}vs{l3}(Δ{d})" for s,la,l3,d in rows)+
      (f". Δmax={best} — anneal легче на ранней фазе" if best is not None else ""))
rec={"t":time.strftime("%F %T"),"stage":"q2-anneal","step":max(an) if an else 0,
     "loss":an[max(an)] if an else None,"note":note}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print(f"[anneal] verdict: Δmax={best}")
EOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: q2 anneal"
echo "=== ОЧЕРЕДЬ v2 ЗАВЕРШЕНА $(date '+%F %T')"
