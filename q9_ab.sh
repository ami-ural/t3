#!/bin/bash
# q9 A/B: CAT-Q (--softq beta 4) vs STE-контроль, ОБА на Muon (производство). 20 матчед-шагов, cosine-20.
set -u
cd /Users/roman/проекты/t3 || exit 1
PY=/Users/roman/Резонанс/.venv312/bin/python
HASH=$(git rev-parse --short HEAD)

swapouts() { memory_pressure 2>/dev/null | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'; }
mem_free() { memory_pressure 2>/dev/null | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'; }
nsteps() { python3 -c "
import json
try: print(sum(1 for l in open('$1/events.jsonl') if (lambda e: e.get('event')=='step' and 'sec' in e)(json.loads(l))))
except Exception: print(0)" 2>/dev/null; }

cat >> Журнал.md << EOF
[$(date '+%F %T')] ЗАПУСК [q9-catq-ab]: код @$HASH. Плечи по 20 шагов (ранний вердикт по правилу заказчика), cosine-20, оба --muon --muon-lr 0.02. A: +--softq --softq-beta 4.0 (обучаемый per-channel порог, мягкая тернаризация, градиент через tanh, без STE). B: контроль (классический absmean+STE = текущее производство). Гипотеза: мягкая проекция снижает ранний шум STE -> loss ниже на матчед-шагах. Порог победы: сглаженный Δ(control-softq)@20 > 0.15. Сторож: grace до 1-го шага, swap>80МБ|free<8%, смерть=CRASH громко, 0 шагов 15 мин, перебор 2.5ч.
EOF
git add Журнал.md && git commit -q -m "журнал-first: q9 CAT-Q A/B"

run_arm() {
  local TAG=$1 EXTRA=$2 OUTD=checkpoints/q9_$1
  python3 - << EOF
import json
c = json.load(open('manifest/probe_cksel.json'))
c['outdir'] = '$PWD/$OUTD'
json.dump(c, open('manifest/q9_$TAG.json','w'), ensure_ascii=False, indent=1)
EOF
  echo "=== [q9-$TAG] старт $(date '+%F %T')"
  nohup $PY src/train_t3.py --config manifest/q9_$TAG.json --steps 20 $EXTRA >> logs/q9_$TAG.log 2>&1 &
  PID=$!; disown; echo $PID > probe.pid
  local START=$(date +%s) KILLED="" S0
  S0=$(swapouts); S0=${S0:-0}
  while true; do
    sleep 20
    ps -p $PID >/dev/null 2>&1 || { KILLED="процесс умер"; break; }
    local EL=$(( $(date +%s) - START ))
    local N=$(nsteps $OUTD); N=${N:-0}
    if [ "$N" -eq 0 ] && [ "$EL" -gt 900 ]; then kill -9 $PID 2>/dev/null; KILLED="0 шагов за 15 мин"; break; fi
    if [ "$N" -ge 1 ]; then
      local S=$(swapouts); S=${S:-$S0}; local SD=$(( S - S0 ))
      local MF=$(mem_free); MF=${MF:-50}
      if [ "$SD" -gt 5000 ] || [ "$MF" -lt 8 ]; then kill -9 $PID 2>/dev/null; KILLED="память: swap+${SD} free=${MF}%"; break; fi
    fi
    [ "$N" -ge 20 ] && { break; }
    [ "$EL" -gt 9000 ] && { kill -9 $PID 2>/dev/null; KILLED="перебор 2.5ч"; break; }
  done
  sleep 3
  if [ -n "$KILLED" ]; then
    echo "CRASH [q9-$TAG]: $KILLED"; tail -5 logs/q9_$TAG.log
  else
    kill -9 $PID 2>/dev/null; sleep 2
    python3 << EOF
import json, time
st=[json.loads(l) for l in open('$OUTD/events.jsonl') if json.loads(l).get('event')=='step' and 'sec' in json.loads(l)]
rec={"t":time.strftime("%F %T"),"stage":"q9-$TAG","step":st[-1]['step'],"loss":st[-1].get('loss'),
     "note":"плечо $TAG CAT-Q A/B (muon обоим, cosine-20)"}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print("[q9-$TAG] ok: steps", len(st), "loss", st[-1].get('loss'))
EOF
    git add manifest/x19_table.jsonl && git commit -q -m "x19: q9 $TAG"
  fi
}

run_arm softq "--muon --muon-lr 0.02 --softq --softq-beta 4.0"
run_arm ste "--muon --muon-lr 0.02"

python3 << 'EOF'
import json
def curve(p):
    return {e['step']:e for e in (json.loads(l) for l in open(p)) if e.get('event')=='step' and 'sec' in e}
sq=curve('checkpoints/q9_softq/events.jsonl')
st_=curve('checkpoints/q9_ste/events.jsonl')
def smooth(c,k=5):
    out={}
    for s in sorted(c):
        win=[i for i in range(max(1,s-k+1),s+1) if i in c]
        out[s]=sum(c[i]['loss'] for i in win)/len(win)
    return out
ssq,sst=smooth(sq),smooth(st_)
rows=[(s, round(sst[ss]-ssq[s],3)) for s in ssq if s in sst]
verdict="CAT-Q ПОБЕДИЛ" if rows and rows[-1][1]>0.15 else ("НИЧЬЯ/ОТРИЦ." if rows and abs(rows[-1][1])<=0.15 else "STE ЛУЧШЕ")
rec={"t":__import__('time').strftime("%F %T"),"stage":"q9-verdict",
     "note":f"CAT-Q A/B (muon обоим): Δ(control-softq)@20={rows[-1][1] if rows else None}; вердикт: {verdict}; ряд: {rows}"}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print("VERDICT:", verdict, "| Δ-ряд:", rows)
EOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: q9 вердикт CAT-Q"
echo "=== Q9 ЗАВЕРШЁН $(date '+%F %T')"
