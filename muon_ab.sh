#!/bin/bash
# Muon A/B: 60 шагов Muon-arm vs 60 шагов AdamW-control, cosine-60, одинаковые seed/данные.
# ЖУРНАЛ-FIRST, сторож (grace на 1-й шаг, затем swap>80МБ|free<8%), громкий CRASH.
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
[$(date '+%F %T')] ЗАПУСК [muon-ab-q8]: код @$HASH. Два плеча по 60 шагов, cosine-60, seed/данные общие (probe_cksel). Плечо 1: --muon --muon-lr 0.02 (тело — Muon Ньютон-Шульц; embed/head/norms — AdamW lr 3e-4). Плечо 2: контроль AdamW (как q7_base). Гипотеза: loss@60 у Muon ниже на 0.3-1.0 (prompt-окно); вердикт по сглаженным кривым. Сторож: grace до 1-го шага, затем swap>80МБ|free<8% + смерть (CRASH громко) + 0 шагов за 12 мин + перебор 5ч/плечо. Тепловая оговорка: плечи идут последовательно, машина греется — сравнение по loss, не по секундам.
EOF
git add Журнал.md && git commit -q -m "журнал-first: muon A/B q8 (2x60 шагов)"

run_arm() { # $1=tag $2=extra_args
  local TAG=$1 EXTRA=$2 OUTD=checkpoints/q8_$1
  python3 - << EOF
import json
c = json.load(open('manifest/probe_cksel.json'))
c['outdir'] = '$PWD/$OUTD'
json.dump(c, open('manifest/q8_$TAG.json','w'), ensure_ascii=False, indent=1)
EOF
  echo "=== [$TAG] старт $(date '+%F %T')"
  nohup $PY src/train_t3.py --config manifest/q8_$TAG.json --steps 60 $EXTRA >> logs/q8_$TAG.log 2>&1 &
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
    [ "$N" -ge 60 ] && { kill -9 $PID 2>/dev/null; break; }
    [ "$EL" -gt 18000 ] && { kill -9 $PID 2>/dev/null; KILLED="перебор 5ч"; break; }
  done
  sleep 3
  if [ -n "$KILLED" ]; then
    echo "CRASH [$TAG]: $KILLED"; tail -5 logs/q8_$TAG.log
    cat >> Журнал.md << EOF
[$(date '+%F %T')] АВАРИЯ [$TAG]: $KILLED
EOF
    git add Журнал.md && git commit -q -m "журнал: авария $TAG"
  else
    python3 << EOF
import json, statistics, time
st=[json.loads(l) for l in open('$OUTD/events.jsonl') if json.loads(l).get('event')=='step' and 'sec' in json.loads(l)]
med=round(statistics.median([x['sec'] for x in st[1:]]),1) if len(st)>1 else None
rec={"t":time.strftime("%F %T"),"stage":"q8-$TAG","median_sec":med,
     "step":st[-1]['step'],"loss":st[-1].get('loss'),
     "note":"плечо $TAG Muon-A/B (cosine-60, 60 шагов)"}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print("[$TAG] ok: steps", len(st), "median", med, "loss", st[-1].get('loss'))
EOF
    git add manifest/x19_table.jsonl && git commit -q -m "x19: q8 $TAG"
  fi
}

run_arm muon "--muon --muon-lr 0.02"
run_arm adamw ""

# ---- итоговое сравнение ----
python3 << 'EOF'
import json, statistics
def curve(p):
    return {e['step']:e for e in (json.loads(l) for l in open(p)) if e.get('event')=='step' and 'sec' in e}
mu=curve('checkpoints/q8_muon/events.jsonl')
ad=curve('checkpoints/q8_adamw/events.jsonl')
def smooth(c,k=5):
    out={}
    for s in sorted(c):
        win=[i for i in range(max(1,s-k+1),s+1) if i in c]
        out[s]=sum(c[i]['loss'] for i in win)/len(win)
    return out
smu,sad=smooth(mu),smooth(ad)
rows=[(s, round(sad[s]-smu[s],3)) for s in smu if s in sad]
med_mu=statistics.median([mu[s]['sec'] for s in mu if s>1]) if len(mu)>1 else None
med_ad=statistics.median([ad[s]['sec'] for s in ad if s>1]) if len(ad)>1 else None
print("степ | Δ(adamw-muon) сглаж.")
for s,d in rows[::5]: print(f"  {s}: {d:+.3f}")
print("Δ@60:", rows[-1] if rows else None, "| opt-time muon:", med_mu, "vs adamw:", med_ad)
verdict="MUON ПОБЕДИЛ" if rows and rows[-1][1]>0.15 else ("МЕРТВАЯ НИЧЬЯ/ОТРИЦ." if rows and abs(rows[-1][1])<=0.15 else "ADAMW ЛУЧШЕ")
rec={"t":__import__('time').strftime("%F %T"),"stage":"q8-verdict",
     "note":f"Muon-A/B (cosine-60): Δ(adamw-muon)@60={rows[-1][1] if rows else None}; opt-sec muon={med_mu} adamw={med_ad}; вердикт: {verdict}; Δ-ряд: {rows[::5]}"}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print("VERDICT:", verdict)
EOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: q8 вердикт Muon A/B"
echo "=== MUON A/B ЗАВЕРШЁН $(date '+%F %T')"
