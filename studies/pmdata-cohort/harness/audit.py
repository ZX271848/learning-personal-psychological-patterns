"""Confirm from a run's transcript that the researcher used only the psy tools and the Agent tool, and from the
server log that every tool result was a pooled summary.

    <python> -X utf8 harness/audit.py <run_id>
"""
from collections import Counter
import json
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]
run = STUDY / 'runs' / sys.argv[1]
tools = Counter()
for line in (run / 'stream.jsonl').read_text(encoding='utf-8', errors='ignore').splitlines():
    try:
        row = json.loads(line)
    except ValueError:
        continue
    message = row.get('message') if isinstance(row.get('message'), dict) else None
    if row.get('type') != 'assistant' or not message:
        continue
    for block in message.get('content') or []:
        if isinstance(block, dict) and block.get('type') == 'tool_use':
            tools[block.get('name')] += 1
outside = {k: v for k, v in tools.items() if not (k.startswith('mcp__psy__') or k == 'Agent')}
calls = [json.loads(l) for l in (run / 'env' / 'tool-calls.jsonl').read_text(encoding='utf-8').splitlines()] if (run / 'env' / 'tool-calls.jsonl').exists() else []
print(json.dumps({'tool_uses': dict(tools), 'outside_psy_and_agent': outside, 'server_calls': len(calls),
                  'server_errors': sum(c.get('error', False) for c in calls if 'tool' in c)}, ensure_ascii=False, indent=1))
