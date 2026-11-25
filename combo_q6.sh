#!/bin/bash
# КОМБО-проба q6: anneal+LISA. ДИСЦИПЛИНА: журнал-first (запись+коммит ДО запуска), сторож обязателен.
set -u
cd /Users/roman/проекты/t3 || exit 1
PY=/Users/roman/Резонанс/.venv312/bin/python
TS=$(date '+%F %T')
HASH=$(git rev-parse --short HEAD)

swapouts() { memory_pressure 2>/dev/null | grep -o 'Swapouts: [0-9]*' | grep -o '[0-9]*'; }
comp_pages() { memory_pressure 2>/dev/null | grep -o 'Pages used by compressor: [0-9]*' | grep -o '[0-9]*'; }
mem_free() { memory_pressure 2>/dev/null | grep -o 'free percentage: [0-9]*' | grep -o '[0-9]*'; }
nsteps() { python3 -c "
import json
try: print(sum(1 for l in open('$1/events.jsonl') if (lambda e: e.get('event')=='step' and 'sec' in e)(json.loads(l))))
except Exception: print(0)" 2>/dev/null; }

# ---- журнал-first ----
cat >> Журнал.md << EOF
[$TS] ЗАПУСК [combo-q6] anneal+LISA: конфиг manifest/q6_combo.json (= probe_cksel + quant_anneal_frac 0.75, --lisa-freeze 0.5, outdir checkpoints/q6_combo, --steps 40 но стоп на 13), код train_t3.py @$HASH. Гипотезы: (а) сек/шаг ~190 (LISA минус ~16%), (б) loss-кривая ≈ anneal-only (q5) в пределах шума -> LISA нейтральна для сходимости. Сторож: swap-delta>1000 | компрессор>300K | free<5%% (poll 10с) + смерть процесса + 0 шагов за 12 мин + перебор 90 мин. Сравнение: сек vs свежая база 199.6с/657 (q7-rebase); loss vs q5_anneal и probe_cksel (сглаживание 3 шага). Прерывание по слову заказчика — kill <pid из probe.pid>.
EOF
git add Журнал.md && git commit -q -m "журнал-first: запуск комбо-q6 anneal+LISA"

# ---- конфиг ----
python3 - << EOF
import json
c = json.load(open('manifest/probe_cksel.json'))
c['quant_anneal_frac'] = 0.75
c['outdir'] = '$PWD/checkpoints/q6_combo'
json.dump(c, open('manifest/q6_combo.json','w'), ensure_ascii=False, indent=1)
EOF

# ---- запуск + сторож ----
echo "=== [combo-q6] старт $TS"
nohup $PY src/train_t3.py --config manifest/q6_combo.json --steps 40 --lisa-freeze 0.5 >> logs/q6_combo.log 2>&1 &
PID=$!; disown; echo $PID > probe.pid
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
  N=$(nsteps checkpoints/q6_combo); N=${N:-0}
  if [ "$N" -eq 0 ] && [ "$EL" -gt 720 ]; then kill -9 $PID 2>/dev/null; KILLED="0 шагов за 12 мин (краш?)"; break; fi
  if [ "$EL" -gt 5400 ]; then kill -9 $PID 2>/dev/null; KILLED="перебор 90 мин"; break; fi
  [ "$N" -ge 13 ] && { kill -9 $PID 2>/dev/null; break; }
done
sleep 3

# ---- вердикт ----
python3 << EOF
import json, statistics, time
def curve(path):
    try:
        return {e['step']: e for e in (json.loads(l) for l in open(path)) if e.get('event')=='step' and 'sec' in e}
    except Exception:
        return {}
cb = curve('checkpoints/q6_combo/events.jsonl')
an = curve('checkpoints/q5_anneal/events.jsonl')
p3 = curve('checkpoints/probe_cksel/events.jsonl')
def smooth(c, k=3):
    out={}
    for s in sorted(c):
        win=[c[i]['loss'] for i in range(max(1,s-k+1), s+1) if i in c]
        out[s]=sum(win)/len(win)
    return out
def secs(c):
    st=[c[s]['sec'] for s in sorted(c) if s>1]
    return round(statistics.median(st[-10:]),1) if st else None
scb, san, sp3 = smooth(cb), smooth(an), smooth(p3)
med = secs(cb); tok = round(131072/med) if med else None
pairs_an=[(s, round(sp3.get(s,0)-san.get(s,0),3)) for s in scb if s in san and s in sp3]
pairs_cb=[(s, round(sp3.get(s,0)-scb.get(s,0),3)) for s in scb if s in sp3]
d_an=[round(scb[s]-san[s],3) for s in scb if s in san]
abort="${KILLED}${EARLY}"
note=(f"АБОРТ: {abort}" if abort else
      f"LISA-time: {med}с/{tok}ток vs база 222.4/589; Δvs№3(сглаж.): комбо {pairs_cb} | anneal-only {pairs_an}; комбо-anneal {d_an}")
rec={"t":time.strftime("%F %T"),"stage":"q6-combo-anneal-lisa","median_sec":med,"tok_s":tok,
     "step":max(cb) if cb else 0,"loss":cb[max(cb)]['loss'] if cb else None,"note":note}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print(f"[combo] verdict: {med}s {tok}tok/s; Δvs3={pairs_cb}; комбо-anneal={d_an}; abort='{abort}'")
EOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: q6 комбо anneal+LISA"
echo "=== COMBO-q6 ЗАВЕРШЁН $(date '+%F %T')"
