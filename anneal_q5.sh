#!/bin/bash
# anneal q5: композитный сторож (swap-delta >1000 | компрессор >300K страниц | free<5%), poll 10с
cd /Users/roman/проекты/t3 || exit 1
PY=/Users/roman/Резонанс/.venv312/bin/python

swapouts() { memory_pressure 2>/dev/null | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'; }
comp_pages() { memory_pressure 2>/dev/null | grep -o 'Pages used by compressor: [0-9]*' | grep -o '[0-9]*'; }
mem_free() { memory_pressure 2>/dev/null | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'; }
nsteps() { python3 -c "
import json
try: print(sum(1 for l in open('$1/events.jsonl') if (lambda e: e.get('event')=='step' and 'sec' in e)(json.loads(l))))
except Exception: print(0)" 2>/dev/null; }

python3 - << EOF
import json
c = json.load(open('manifest/probe_cksel.json'))
c['quant_anneal_frac'] = 0.75
c['outdir'] = '$PWD/checkpoints/q5_anneal'
json.dump(c, open('manifest/q5_anneal.json','w'), ensure_ascii=False, indent=1)
EOF
echo "=== [anneal q5] старт $(date '+%F %T')"
nohup $PY src/train_t3.py --config manifest/q5_anneal.json --steps 40 >> logs/q5_anneal.log 2>&1 &
PID=$!; disown; echo $PID > probe.pid
START=$(date +%s) KILLED="" EARLY="" LASTN=0
S0=$(swapouts); S0=${S0:-0}
while true; do
  sleep 10
  S=$(swapouts); S=${S:-$S0}; SD=$(( S - S0 ))
  CP=$(comp_pages); CP=${CP:-0}
  MF=$(mem_free); MF=${MF:-50}
  if [ "$SD" -gt 1000 ] || [ "$CP" -gt 300000 ] || [ "$MF" -lt 5 ]; then
    kill -9 $PID 2>/dev/null; KILLED="память: swap+${SD} компрессор=${CP} free=${MF}%"
    break
  fi
  ps -p $PID >/dev/null 2>&1 || break
  EL=$(( $(date +%s) - START ))
  N=$(nsteps checkpoints/q5_anneal); N=${N:-0}
  if [ "$N" -eq 0 ] && [ "$EL" -gt 720 ]; then kill -9 $PID 2>/dev/null; KILLED="0 шагов за 12 мин"; break; fi
  if [ "$EL" -gt 5400 ]; then kill -9 $PID 2>/dev/null; KILLED="перебор 90 мин"; break; fi
  if [ "$N" -ge 8 ] && [ "$N" -gt "$LASTN" ]; then
    LASTN=$N
    DMAX=$(python3 -c "
import json
an={e['step']:e['loss'] for e in (json.loads(l) for l in open('checkpoints/q5_anneal/events.jsonl')) if e.get('event')=='step'}
p3={e['step']:e['loss'] for e in (json.loads(l) for l in open('checkpoints/probe_cksel/events.jsonl')) if e.get('event')=='step'}
ds=[round(p3[s]-an[s],3) for s in an if s in p3]
print(max(ds) if ds else -1)" 2>/dev/null)
    echo "[anneal] шаг $N: Δmax=${DMAX} (swap+${SD} comp=${CP} free=${MF}%)"
    if [ -n "$DMAX" ] && [ "$(python3 -c "print(1 if $DMAX < 0.15 else 0)" 2>/dev/null)" = "1" ]; then kill -9 $PID 2>/dev/null; EARLY="досрочно: Δmax=$DMAX < 0.15 (эффекта нет)"; break; fi
  fi
  [ "$N" -ge 13 ] && { kill -9 $PID 2>/dev/null; break; }
done
sleep 3
python3 << EOF
import json, time
try:
    an={e['step']:e['loss'] for e in (json.loads(l) for l in open('checkpoints/q5_anneal/events.jsonl')) if e.get('event')=='step'}
    p3={e['step']:e['loss'] for e in (json.loads(l) for l in open('checkpoints/probe_cksel/events.jsonl')) if e.get('event')=='step'}
except Exception:
    an={}
rows=[(s,an[s],p3[s],round(p3[s]-an[s],3)) for s in sorted(an) if s in p3]
best=max((r[3] for r in rows), default=None)
abort="${KILLED}${EARLY}"
note=(f"АБОРТ: {abort}" if abort else
      "; ".join(f"ш{s}:{la}vs{l3}(Δ{d})" for s,la,l3,d in rows)+
      (f". Δmax={best} — anneal легче ранней фазы" if best is not None else ""))
rec={"t":time.strftime("%F %T"),"stage":"q5-anneal","step":max(an) if an else 0,
     "loss":an[max(an)] if an else None,"note":note}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print(f"[anneal] verdict: Δmax={best} abort='{abort}'")
EOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: q5 anneal"
echo "=== ANNEAL q5 ЗАВЕРШЁН $(date '+%F %T')"
