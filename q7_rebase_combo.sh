#!/bin/bash
# q7: РЕБАЗИРОВКА (8 шагов, чистая база probe_cksel) -> КОМБО q6 (база+LISA 0.5+anneal 0.75, 13 шагов)
# ДИСЦИПЛИНА: журнал-first перед КАЖДЫМ запуском; сторож: swap-delta>1000 | компрессор>300K | free<5% (poll 10с)
set -u
cd /Users/roman/проекты/t3 || exit 1
PY=/Users/roman/Резонанс/.venv312/bin/python
HASH=$(git rev-parse --short HEAD)

swapouts() { memory_pressure 2>/dev/null | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'; }
comp_pages() { memory_pressure 2>/dev/null | grep -o 'Pages used by compressor: [0-9]*' | grep -o '[0-9]*'; }
mem_free() { memory_pressure 2>/dev/null | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'; }
nsteps() { python3 -c "
import json
try: print(sum(1 for l in open('$1/events.jsonl') if (lambda e: e.get('event')=='step' and 'sec' in e)(json.loads(l))))
except Exception: print(0)" 2>/dev/null; }

journal_first() { # $1=тег $2=описание
  cat >> Журнал.md << EOF
[$(date '+%F %T')] ЗАПУСК [$1]: код train_t3.py @$HASH. $2
EOF
  git add Журнал.md && git commit -q -m "журнал-first: $1"
}

watch_run() { # $1=outdir $2=target_steps $3=cap_sec; echo состояние в KILLED/EARLY, PID глобальный
  local OUTD=$1 TARGET=$2 CAP=$3
  START=$(date +%s) KILLED="" EARLY=""
  S0=$(swapouts); S0=${S0:-0}
  while true; do
    sleep 10
    S=$(swapouts); S=${S:-$S0}; SD=$(( S - S0 ))
    CP=$(comp_pages); CP=${CP:-0}
    MF=$(mem_free); MF=${MF:-50}
    if [ "$SD" -gt 1000 ] || [ "$CP" -gt 300000 ] || [ "$MF" -lt 5 ]; then
      kill -9 $PID 2>/dev/null; KILLED="память: swap+${SD} компрессор=${CP} free=${MF}%"; break
    fi
    ps -p $PID >/dev/null 2>&1 || break
    EL=$(( $(date +%s) - START ))
    N=$(nsteps $OUTD); N=${N:-0}
    if [ "$N" -eq 0 ] && [ "$EL" -gt 720 ]; then kill -9 $PID 2>/dev/null; KILLED="0 шагов за 12 мин (краш?)"; break; fi
    if [ "$EL" -gt "$CAP" ]; then kill -9 $PID 2>/dev/null; KILLED="перебор $((CAP/60)) мин"; break; fi
    [ "$N" -ge "$TARGET" ] && { kill -9 $PID 2>/dev/null; break; }
  done
  sleep 3
}

# ---------- РЕБАЗИРОВКА ----------
journal_first "rebase-q7" "чистая база q7_base.json (= probe_cksel pipe+mb2+cksel2, БЕЗ anneal/LISA), outdir checkpoints/q7_base, --steps 8, стоп на 8. Зачем: база 222.4с (probe3) мерилась на горячей машине 22.11 и деградировала 199->242с; anneal q5 показал плато ~190с на текущем состоянии — нужна свежая база для приписываемого вердикта LISA. Сторож: swap/компрессор/free 10с + смерть + 12мин + 45мин. Гипотеза: медиана степов 3-8 ~185-195с."
python3 - << EOF
import json
c = json.load(open('manifest/probe_cksel.json'))
c['outdir'] = '$PWD/checkpoints/q7_base'
json.dump(c, open('manifest/q7_base.json','w'), ensure_ascii=False, indent=1)
EOF
echo "=== [rebase] старт $(date '+%F %T')"
nohup $PY src/train_t3.py --config manifest/q7_base.json --steps 8 >> logs/q7_base.log 2>&1 &
PID=$!; disown; echo $PID > probe.pid
watch_run checkpoints/q7_base 8 2700
python3 << EOF
import json, statistics, time
try:
    st=[json.loads(l) for l in open('checkpoints/q7_base/events.jsonl') if json.loads(l).get('event')=='step' and 'sec' in json.loads(l) and json.loads(l)['step']>1]
except Exception:
    st=[]
med = round(statistics.median([x['sec'] for x in st[-6:]]),1) if len(st)>=3 else None
tok = round(131072/med) if med else None
rec={"t":time.strftime("%F %T"),"stage":"q7-rebase","median_sec":med,"tok_s":tok,
     "step":st[-1]['step'] if st else 0,
     "note":("АБОРТ: ${KILLED}${EARLY}" if ("${KILLED}${EARLY}") else
             f"СВЕЖАЯ БАЗА (состояние машины 23.11 ~02:50) vs старая 222.4с/589 (probe3, горячая машина 22.11)")}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print(f"[rebase] verdict: {med}s {tok}tok/s abort='${KILLED}${EARLY}'")
EOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: q7 свежая база"

# ---------- КОМБО ----------
journal_first "combo-q6b" "КОМБО база+LISA 0.5+anneal 0.75: manifest/q6_combo.json, --steps 40 стоп на 13, outdir checkpoints/q6_combo. Гипотезы: (а) сек/шаг ~0.83x свежей базы (LISA минус dW 50% слоёв), (б) loss ~ anneal-only (q5) в пределах шума. Вердикт LISA по секундам против q7-rebase; anneal по-прежнему под вопросом (13-шаговый горизонт дал -1.0). Сторож тот же."
python3 - << EOF
import json
c = json.load(open('manifest/probe_cksel.json'))
c['quant_anneal_frac'] = 0.75
c['outdir'] = '$PWD/checkpoints/q6_combo'
json.dump(c, open('manifest/q6_combo.json','w'), ensure_ascii=False, indent=1)
EOF
echo "=== [combo] старт $(date '+%F %T')"
nohup $PY src/train_t3.py --config manifest/q6_combo.json --steps 40 --lisa-freeze 0.5 >> logs/q6_combo.log 2>&1 &
PID=$!; disown; echo $PID > probe.pid
watch_run checkpoints/q6_combo 13 5400
python3 << EOF
import json, statistics, time
def curve(p):
    try:
        return {e['step']:e for e in (json.loads(l) for l in open(p)) if e.get('event')=='step' and 'sec' in e}
    except Exception:
        return {}
cb=curve('checkpoints/q6_combo/events.jsonl')
an=curve('checkpoints/q5_anneal/events.jsonl')
b7=curve('checkpoints/q7_base/events.jsonl')
def smooth(c,k=3):
    out={}
    for s in sorted(c):
        win=[i for i in range(max(1,s-k+1),s+1) if i in c]
        out[s]=sum(c[i]['loss'] for i in win)/len(win)
    return out
scb,san,sb7=smooth(cb),smooth(an),smooth(b7)
st=[cb[s]['sec'] for s in sorted(cb) if s>1]
med=round(statistics.median(st[-10:]),1) if st else None
tok=round(131072/med) if med else None
stb=[b7[s]['sec'] for s in sorted(b7) if s>1]
medb=round(statistics.median(stb[-6:]),1) if len(stb)>=3 else None
pairs_b7=[(s,round(sb7[s],3)) for s in scb if s in sb7]
d_an=[round(scb[s]-san[s],3) for s in scb if s in san]
abort="${KILLED}${EARLY}"
note=(f"АБОРТ: {abort}" if abort else
      f"LISA-time: {med}с/{tok}ток vs свежая база {medb}с; loss-комбо vs база: {pairs_b7}; комбо-anneal: {d_an}")
rec={"t":time.strftime("%F %T"),"stage":"q6-combo-anneal-lisa","median_sec":med,"tok_s":tok,
     "step":max(cb) if cb else 0,"loss":cb[max(cb)]['loss'] if cb else None,"note":note}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print(f"[combo] verdict: {med}s/{tok}tok vs base {medb}s; loss vs base: {pairs_b7}; abort='{abort}'")
EOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: q6 комбо anneal+LISA vs свежая база"
echo "=== q7 ЗАВЕРШЁН $(date '+%F %T')"
