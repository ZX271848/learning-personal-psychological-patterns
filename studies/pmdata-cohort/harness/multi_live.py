"""Live view of a multi-researcher study, read-only: roles done and running with their cost, the shared tree,
reviews, and the latest researcher's last words.

    <python> -X utf8 harness/multi_live.py <run_id> [--since N]
"""
import json
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]
run = STUDY / 'runs' / sys.argv[1]
recent = int(sys.argv[sys.argv.index('--since') + 1]) if '--since' in sys.argv else 8
env = run / 'env'


def lines(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


status = json.loads((run / 'status.json').read_text(encoding='utf-8')) if (run / 'status.json').exists() else {}
print(f"state {status.get('state', 'starting')} | researcher {status.get('researcher_cny', 0)} CNY | review {status.get('review_cny', 0)} CNY | roles done {status.get('roles_done', 0)}")
for row in lines(run / 'roles.jsonl'):
    if row.get('role'):
        print(f"   done {row['role']:22} scope {str(row['scope'])[-22:]:24} {row['stop_reason']:22} {row['cny']} CNY {row['messages']} msgs")
    else:
        print(f"   skip {str(row['scope'])[-22:]:24} {row['skipped']}")
roles = sorted((run / 'roles').iterdir(), key=lambda p: p.stat().st_mtime) if (run / 'roles').exists() else []
done = {r['role'] for r in lines(run / 'roles.jsonl') if r.get('role')}
current = [p for p in roles if p.name not in done]
for p in current:
    cost = lines(p / 'cost.jsonl')
    budget = env / f'query-budget-{p.name}.json'
    used = json.loads(budget.read_text(encoding='utf-8'))['used'] if budget.exists() else 0
    print(f"   running {p.name:20} {cost[-1]['cny'] if cost else 0} CNY {cost[-1]['messages'] if cost else 0} msgs | pooled results used {used}")
tree = json.loads((env / 'tree.json').read_text(encoding='utf-8')) if (env / 'tree.json').exists() else {'nodes': {}}
measurements = json.loads((env / 'measurements.json').read_text(encoding='utf-8')) if (env / 'measurements.json').exists() else {}
print(f'measurements: {len(measurements)}')
print('tree:')
for n in sorted(tree['nodes'].values(), key=lambda n: (n['parent_id'] or '', n['side'] or '')):
    c = n['card']
    print(f"   {n['id'][-6:]} parent {str(n['parent_id'])[-6:]}/{n['side']} by {n.get('role')} | {c.get('kind', 'PERSON'):10} | higher={c.get('higher_stress_side')} cut={c['cut'].get('mode')} | {c['title'][:80]}")
for r in lines(env / 'reviews.jsonl')[-6:]:
    print(f"   review {r['decision']:6} | {r['title'][:50]} | {r['reason'][:120]}")
if current:
    texts = []
    for row in lines(current[-1] / 'stream.jsonl'):
        msg = row.get('message') if isinstance(row.get('message'), dict) else None
        if row.get('type') == 'assistant' and msg and not row.get('parent_tool_use_id'):
            for block in msg.get('content') or []:
                if isinstance(block, dict) and block.get('type') == 'text' and block.get('text', '').strip():
                    texts.append(block['text'].strip())
                elif isinstance(block, dict) and block.get('type') == 'tool_use':
                    a = block.get('input') or {}
                    hint = a.get('name') or (a.get('spec') or {}).get('name') or (a.get('card') or {}).get('title') or ''
                    texts.append(f"[{block.get('name', '').replace('mcp__psy__', '')}] {hint}"[:120])
    print(f'{current[-1].name}, last steps:')
    for t in texts[-recent:]:
        print('   ', t.replace('\n', ' ')[:300])
