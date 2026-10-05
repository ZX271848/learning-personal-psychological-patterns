"""Reopen one researcher of a multi-researcher study so that `multi.py --resume` continues it in its own session:
its row in roles.jsonl is removed (a copy of the file is kept) and the reason is recorded in run.json.

    <python> -X utf8 harness/reopen_role.py <run_id> <role> "<why>"
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

run = Path(__file__).resolve().parents[1] / 'runs' / sys.argv[1]
role, why = sys.argv[2], sys.argv[3]
rows_path = run / 'roles.jsonl'
shutil.copy2(rows_path, run / f'roles.before-reopen-{role}.jsonl')
rows = [l for l in rows_path.read_text(encoding='utf-8').splitlines() if l.strip()]
keep = [l for l in rows if json.loads(l).get('role') != role]
rows_path.write_text('\n'.join(keep) + '\n', encoding='utf-8')
meta = json.loads((run / 'run.json').read_text(encoding='utf-8'))
meta.setdefault('changes', []).append({'time': datetime.now(timezone.utc).isoformat(), 'reopened_role': role, 'why': why})
(run / 'run.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'{role}: {len(rows) - len(keep)} row removed; {len(keep)} kept')
