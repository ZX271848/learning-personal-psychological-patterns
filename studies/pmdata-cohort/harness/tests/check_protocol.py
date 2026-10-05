"""Drive the MCP server over stdio with a few requests (no API) and print what comes back; also checks the
pooled-results allowance: counted calls decrease it, a failed call gives its unit back, view_tree is free.

    <python> -X utf8 harness/tests/check_protocol.py
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HARNESS = Path(__file__).resolve().parents[1]
STUDY = HARNESS.parent
env = Path(tempfile.mkdtemp()) / 'env'
good = {'name': 'x', 'description': 'x', 'code': 'def analyze(data):\n    return {"days": len(data["rows"])}\n'}
bad = {'name': 'x', 'description': 'x', 'code': 'def analyze(data):\n    return 1 / 0\n'}
scope = {'current_paths': ['date'], 'history_paths': [], 'history_days': 0}
msgs = [{'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-06-18'}},
        {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
        {'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call', 'params': {'name': 'data_schema', 'arguments': {}}}]
for i in range(2):
    msgs.append({'jsonrpc': '2.0', 'id': 10 + i, 'method': 'tools/call', 'params': {'name': 'observe', 'arguments': {'spec': good, 'input_scope': scope}}})
msgs.append({'jsonrpc': '2.0', 'id': 20, 'method': 'tools/call', 'params': {'name': 'observe', 'arguments': {'spec': bad, 'input_scope': scope}}})
msgs.append({'jsonrpc': '2.0', 'id': 21, 'method': 'tools/call', 'params': {'name': 'view_tree', 'arguments': {}}})
msgs.append({'jsonrpc': '2.0', 'id': 22, 'method': 'tools/call', 'params': {'name': 'read_doc', 'arguments': {'name': 'task'}}})
steps_scope = {'current_paths': ['wearable.measurements.steps_sum'], 'history_paths': [], 'history_days': 0}
profile = {'name': 'median_daily_steps', 'description': 'Median steps_sum over days with a value; None below 5 days.', 'unit': 'steps', 'input_scope': steps_scope,
           'code': 'import statistics\ndef profile(rows):\n    xs = [r["observation"]["wearable"]["measurements"].get("steps_sum") for r in rows]\n'
                   '    xs = [x for x in xs if x is not None]\n    return float(statistics.median(xs)) if len(xs) >= 5 else None\n'}
msgs.append({'jsonrpc': '2.0', 'id': 30, 'method': 'tools/call', 'params': {'name': 'save_profile', 'arguments': profile}})
msgs.append({'jsonrpc': '2.0', 'id': 31, 'method': 'tools/call', 'params': {'name': 'observe', 'arguments': {'spec': good, 'input_scope': scope, 'by_profile': 'PROFILE_ID'}}})
msgs.append({'jsonrpc': '2.0', 'id': 32, 'method': 'tools/call', 'params': {'name': 'create_node', 'arguments': {'card': {
    'unit': 'person', 'title': 'More active people against less active people', 'explanation': 'Activity level may change what sleep means.',
    'profile_id': 'PROFILE_ID', 'cut': {'mode': 'quantile', 'value': 0.5}}}}})
msgs.append({'jsonrpc': '2.0', 'id': 33, 'method': 'tools/call', 'params': {'name': 'view_tree', 'arguments': {}}})
import hashlib
pid = 'p_' + hashlib.sha256((profile['code'] + json.dumps({'current_paths': steps_scope['current_paths'], 'history_paths': [], 'history_days': 0}, sort_keys=True)).encode()).hexdigest()[:20]
text = ''.join(json.dumps(m) + '\n' for m in msgs).replace('PROFILE_ID', pid)
p = subprocess.run([sys.executable, '-X', 'utf8', str(HARNESS / 'mcp_server.py'), '--env', str(env), '--data', str(STUDY / 'data'), '--no-review'],
                   input=text.encode(), capture_output=True, timeout=900)
for line in p.stdout.decode('utf-8').splitlines():
    r = json.loads(line)
    res = r.get('result', {})
    if 'tools' in res:
        print('tools:', [t['name'] for t in res['tools']])
    elif 'content' in res:
        t = json.loads(res['content'][0]['text'])
        extra = t.get('by_profile') or t.get('assessment', {}).get('sides') or ''
        print(r['id'], 'isError', res['isError'], '| remaining', t.get('pooled_results_remaining'), '|',
              (t.get('message') or t.get('first_error') or t.get('name') or t.get('profile_id') or str(t.get('participants', ''))[:40])[:70],
              '|', str(extra)[:160])
    else:
        print(r['id'], str(res)[:60])
print('budget file:', (env / 'query-budget.json').read_text(encoding='utf-8'))
print('stderr:', p.stderr.decode('utf-8', 'ignore')[-400:] or '(empty)')
# the same server with person splits switched off: fewer tools, filtered documents, person tools refused
off = msgs[:2] + [{'jsonrpc': '2.0', 'id': 40, 'method': 'tools/call', 'params': {'name': 'read_doc', 'arguments': {'name': 'task'}}},
                  {'jsonrpc': '2.0', 'id': 41, 'method': 'tools/call', 'params': {'name': 'save_profile', 'arguments': profile}}]
p2 = subprocess.run([sys.executable, '-X', 'utf8', str(HARNESS / 'mcp_server.py'), '--env', str(env.parent / 'env-off'), '--data', str(STUDY / 'data'),
                     '--no-review', '--no-person-splits'], input=''.join(json.dumps(m) + '\n' for m in off).encode(), capture_output=True, timeout=300)
for line in p2.stdout.decode('utf-8').splitlines():
    r = json.loads(line)
    res = r.get('result', {})
    if 'tools' in res:
        print('day-only tools:', [t['name'] for t in res['tools']])
        print('day-only card schema keys:', sorted(next(t for t in res['tools'] if t['name'] == 'create_node')['inputSchema']['properties']['card']['properties']))
    elif 'content' in res:
        t = json.loads(res['content'][0]['text'])
        if r['id'] == 40:
            low = t['text'].lower()
            print('day-only task doc | mentions profile:', 'profile' in low, '| mentions person split:', 'person split' in low, '| markers left:', '<!--' in t['text'])
        else:
            print(r['id'], 'isError', res['isError'], '|', (t.get('message') or '')[:80])
shutil.rmtree(env.parent, ignore_errors=True)
