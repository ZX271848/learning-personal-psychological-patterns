"""Live view of a running (or finished) cohort study, read-only: cost, allowance, tool calls, measurements, tree,
reviews, and the researcher's latest words.

    <python> -X utf8 harness/live.py <run_id> [--since N]   (N = number of recent tool calls to list, default 12)
"""
from collections import Counter
import json
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]
run = STUDY / 'runs' / sys.argv[1]
recent = int(sys.argv[sys.argv.index('--since') + 1]) if '--since' in sys.argv else 12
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
cost = lines(run / 'cost.jsonl')
budget = json.loads((env / 'query-budget.json').read_text(encoding='utf-8')) if (env / 'query-budget.json').exists() else {'used': 0, 'limit': 100}
calls = [c for c in lines(env / 'tool-calls.jsonl') if 'tool' in c]
print(f"state {status.get('state') or status.get('stop_reason')} | cost {cost[-1]['cny'] if cost else 0} CNY | messages {cost[-1]['messages'] if cost else 0}"
      f" | pooled results used {budget['used']}/{budget['limit']} | tool calls {len(calls)} (errors {sum(c['error'] for c in calls)})")
print('tools:', dict(Counter(c['tool'] for c in calls)))
print('recent calls:')
for c in calls[-recent:]:
    print(f"   {c['time'][11:19]} {c['tool']:20} {'ERROR' if c['error'] else 'ok   '} {c['seconds']:6.1f}s {c['result_chars']:6d} chars")
measurements = json.loads((env / 'measurements.json').read_text(encoding='utf-8')) if (env / 'measurements.json').exists() else {}
print('measurements:')
for m in measurements.values():
    print(f"   {m['name']:36} fit={m['has_fit']} | {m['description'][:110]}")
tree = json.loads((env / 'tree.json').read_text(encoding='utf-8')) if (env / 'tree.json').exists() else {'nodes': {}}
print('tree:')
profiles = json.loads((env / 'profiles.json').read_text(encoding='utf-8')) if (env / 'profiles.json').exists() else {}
for p in profiles.values():
    print(f"   profile {p['name']:28} | {p['description'][:110]}")
for n in tree['nodes'].values():
    c = n['card']
    if c.get('unit') == 'person':
        print(f"   {n['id'][-6:]} parent {str(n['parent_id'])[-6:]}/{n['side']} | PERSON     | profile={profiles.get(c['profile_id'], {}).get('name', '?')} cut={c['cut']} | {c['title'][:80]}")
    else:
        print(f"   {n['id'][-6:]} parent {str(n['parent_id'])[-6:]}/{n['side']} | {c['kind']:10} | higher={c['higher_stress_side']} cut={c['cut']['mode']} | {c['title'][:80]}")
for r in lines(env / 'reviews.jsonl'):
    print(f"   review {r['decision']:6} | {r['title'][:50]} | {r['reason'][:140]}")
# the researcher's own words: last assistant text blocks in the transcript
texts = []
for row in lines(run / 'stream.jsonl'):
    msg = row.get('message') if isinstance(row.get('message'), dict) else None
    if row.get('type') == 'assistant' and msg and not row.get('parent_tool_use_id'):
        for block in msg.get('content') or []:
            if isinstance(block, dict) and block.get('type') == 'text' and block.get('text', '').strip():
                texts.append(block['text'].strip())
            elif isinstance(block, dict) and block.get('type') == 'tool_use':
                name = block.get('name', '')
                a = block.get('input') or {}
                hint = a.get('name') or (a.get('spec') or {}).get('name') or (a.get('card') or {}).get('title') or ''
                texts.append(f"[{name.replace('mcp__psy__', '')}] {hint}"[:120])
print('researcher, last steps:')
for t in texts[-10:]:
    print('   ', t.replace('\n', ' ')[:300])
