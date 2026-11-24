#!/bin/bash
cd /Users/roman/проекты/t3
PY=/Users/roman/Резонанс/.venv312/bin/python
echo "=== dense-arm старт $(date '+%T')"
$PY moe_proxy.py --arm dense --steps 300 --outdir checkpoints/moeab_dense >> logs/moeab_dense.log 2>&1
echo "=== moe-arm старт $(date '+%T')"
$PY moe_proxy.py --arm moe --steps 300 --outdir checkpoints/moeab_moe >> logs/moeab_moe.log 2>&1
python3 << 'PYEOF'
import json
def curve(p):
    return [json.loads(l) for l in open(p) if json.loads(l).get('event')=='step']
d = curve('checkpoints/moeab_dense/events.jsonl')
m = curve('checkpoints/moeab_moe/events.jsonl')
ld = sum(x['loss'] for x in d[-20:])/min(20,len(d))
lm = sum(x['loss'] for x in m[-20:])/min(20,len(m))
wall_d = sum(x['sec'] for x in d); wall_m = sum(x['sec'] for x in m)
verdict = "MoE НЕ ХУЖЕ (приём)" if lm <= ld + 0.05 else "MoE ПРОСЕЛ (отклонить)"
rec = {"t": __import__('time').strftime("%F %T"), "stage": "moe-ab-verdict",
 "note": f"dense loss20={ld:.3f} wall={wall_d/60:.0f}мин | moe loss20={lm:.3f} wall={wall_m/60:.0f}мин | вердикт: {verdict} (критерий: рассуждение/loss при сопоставимых токенах)"}
open('manifest/x19_table.jsonl','a').write(json.dumps(rec, ensure_ascii=False)+"\n")
print("VERDICT:", verdict, f"| dense {ld:.3f} | moe {lm:.3f}")
PYEOF
git add manifest/x19_table.jsonl && git commit -q -m "x19: вердикт MoE A/B"
echo "=== MOE A/B ЗАВЕРШЁН $(date '+%T')"
