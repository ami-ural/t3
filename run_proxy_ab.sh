#!/bin/bash
cd /Users/roman/проекты/t3
PY=/Users/roman/Резонанс/.venv312/bin/python
# дождаться конца direct-арма (живёт вне этой задачи)
while pgrep -f "proxy_fold.py --arm direct" >/dev/null; do sleep 30; done
echo "=== direct завершён $(date '+%T'), старт fold"
nohup $PY proxy_fold.py --arm fold --steps 300 --fold-r 256 --fold-frac 0.5 --outdir checkpoints/proxy_fold >> logs/proxy_fold.log 2>&1 & disown
sleep 20
pgrep -f "proxy_fold.py --arm fold" >/dev/null && echo "fold жив" || { echo "CRASH fold на старте"; tail -5 logs/proxy_fold.log; exit 1; }
while pgrep -f "proxy_fold.py --arm fold" >/dev/null; do sleep 30; done
python3 << 'PYEOF'
import json, time
def curve(p):
    try: return {e['step']:e for e in (json.loads(l) for l in open(p)) if e.get('event')=='step'}
    except Exception: return {}
d=curve('checkpoints/proxy_direct/events.jsonl'); f=curve('checkpoints/proxy_fold/events.jsonl')
ud=[sum(d[i]['sec'] for i in d)]; uf=[sum(f[i]['sec'] for i in f)]
wd=ud[0] if ud else 0; wf=uf[0] if uf else 0
ld=[d[s]['loss'] for s in sorted(d)]; lf=[f[s]['loss'] for s in sorted(f)]
import statistics
sd=statistics.mean(ld[-10:]) if len(ld)>=10 else (ld[-1] if ld else None)
sf=statistics.mean(lf[-10:]) if len(lf)>=10 else (lf[-1] if lf else None)
rec={"t":time.strftime("%F %T"),"stage":"proxy-verdict",
 "note":f"subspace-proxy: direct wall={wd/60:.0f}мин loss10={sd} | fold wall={wf/60:.0f}мин loss10={sf} | fold loss@matched-wall={ None }"}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec,ensure_ascii=False)+"\n")
print(f"direct: {wd/60:.0f} мин, loss10={sd} | fold: {wf/60:.0f} мин, loss10={sf}")
PYEOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: proxy-verdict subspace"
echo "=== PROXY A/B ЗАВЕРШЁН $(date '+%T')"
