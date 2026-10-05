"""Launch one cohort study: Claude Code on deepseek-flash as the researcher, confined to the psy MCP server.

    <python> -X utf8 harness/run.py [--budget-cny 10] [--no-review] [--dry-run]

The researcher process gets a fresh Claude Code config (no subscription credentials, no CLAUDE.md, no skills), the
Agent tool and the psy MCP tools only; file, shell and web tools are denied. Every assistant message of the session
and its subagents is priced from the transcripts; at the budget the process tree is stopped and the tree in the
environment at that moment is frozen. Runs live in <study>/runs/<run_id>/.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(HERE))
import targets  # noqa: E402
from cohort_env import PERSONALIZATION  # noqa: E402
from psych_agent.billing import usage_cost_cny  # noqa: E402

CLAUDE = Path.home() / '.local' / 'bin' / ('claude.exe' if os.name == 'nt' else 'claude')
PYTHON = Path(sys.executable).resolve() if os.name == 'nt' else Path(sys.executable).absolute()   # keep the venv on POSIX
POPEN = {} if os.name == 'nt' else {'start_new_session': True}      # POSIX: the researcher's process group can be killed as a whole
DATA = STUDY / 'data'
WORK_BASE = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'psy-cohort'


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


PROJECTS = Path.home() / '.claude' / 'projects'


class Biller:
    """Price every assistant message of this session (main thread and subagents)."""
    def __init__(self, group, session, usd_cny, started_epoch, projects_dir=PROJECTS):
        self.group, self.session, self.usd_cny = group, session, usd_cny
        self.projects_dir = Path(projects_dir)
        self.started_epoch = started_epoch
        self.offsets, self.messages, self.files = {}, {}, set()

    def files_for_session(self):
        found = []
        for path in self.projects_dir.rglob('*.jsonl'):
            if path in self.files:
                found.append(path)
                continue
            try:
                if path.stat().st_mtime < self.started_epoch - 5:
                    continue
                head = path.read_text(encoding='utf-8', errors='ignore')[:20000]
            except OSError:
                continue
            if self.session in head:
                self.files.add(path)
                found.append(path)
        return found

    def scan(self):
        for path in self.files_for_session():
            with path.open('rb') as stream:
                stream.seek(self.offsets.get(path, 0))
                data = stream.read()
            end = data.rfind(b'\n') + 1
            self.offsets[path] = self.offsets.get(path, 0) + end
            for line in data[:end].splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                message = row.get('message') if isinstance(row.get('message'), dict) else None
                if row.get('type') != 'assistant' or not message or not message.get('usage'):
                    continue
                key = (str(path), message.get('id') or row.get('uuid'))
                try:
                    epoch = datetime.fromisoformat(str(row.get('timestamp')).replace('Z', '+00:00')).timestamp()
                except ValueError:
                    epoch = time.time()
                self.messages[key] = {'usage': message['usage'], 'model': message.get('model'),
                                      'time': epoch, 'sidechain': bool(row.get('isSidechain'))}
        return self.total()

    def price(self, item):
        u = item['usage']
        read = int(u.get('cache_read_input_tokens') or 0)
        create = int(u.get('cache_creation_input_tokens') or 0)
        fresh = int(u.get('input_tokens') or 0)
        out = int(u.get('output_tokens') or 0)
        if self.group == 'deepseek':
            return usage_cost_cny({'prompt_tokens': fresh + read + create, 'prompt_cache_hit_tokens': read,
                                   'completion_tokens': out}, item['time'])
        return None   # opus: Claude Code's own --max-budget-usd enforces the list-price limit

    def total(self):
        tokens = {'input': 0, 'cache_read': 0, 'cache_creation': 0, 'output': 0}
        cny, models = 0.0, set()
        for item in self.messages.values():
            u = item['usage']
            tokens['input'] += int(u.get('input_tokens') or 0)
            tokens['cache_read'] += int(u.get('cache_read_input_tokens') or 0)
            tokens['cache_creation'] += int(u.get('cache_creation_input_tokens') or 0)
            tokens['output'] += int(u.get('output_tokens') or 0)
            models.add(item['model'])
            price = self.price(item)
            cny += price or 0.0
        return {'messages': len(self.messages), 'sidechain_messages': sum(i['sidechain'] for i in self.messages.values()),
                'tokens': tokens, 'models': sorted(m for m in models if m), 'transcript_files': len(self.files),
                'cny': round(cny, 4) if self.group == 'deepseek' else None}


def kill_tree(pid):
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True)
        return
    import signal
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def build(args):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = '-'.join(['cohort'] + ([] if PERSONALIZATION else ['shared']) + ([] if targets.NAME == 'stress' else [targets.NAME]) + [stamp])
    run = STUDY / 'runs' / run_id
    env_dir = run / 'env'
    workspace = WORK_BASE / run_id / 'workspace'
    for d in (env_dir, workspace):
        d.mkdir(parents=True, exist_ok=False)
    server_args = ['-X', 'utf8', str(HERE / 'mcp_server.py'), '--env', str(env_dir), '--data', str(DATA)]
    if args.no_review:
        server_args.append('--no-review')
    study = json.loads((STUDY / 'settings.json').read_text(encoding='utf-8'))
    person_splits = bool(study.get('person_splits', False))
    if not person_splits:
        server_args.append('--no-person-splits')
    docs = Path(args.docs).resolve()                   # the document set of this run: harness/docs or a frozen variant
    server_args += ['--docs', str(docs)]
    from mcp_server import render_doc
    system_main = run / 'system-main.md'              # the system note rendered for this study's switch
    system_main.write_text(render_doc((docs / 'system-main.md').read_text(encoding='utf-8'), person_splits), encoding='utf-8')
    system_sub = run / 'system-subagent.md'
    system_sub.write_text(render_doc((docs / 'system-subagent.md').read_text(encoding='utf-8'), person_splits), encoding='utf-8')
    mcp = {'mcpServers': {'psy': {'type': 'stdio', 'command': str(PYTHON), 'args': server_args}}}
    settings = {'permissions': {'allow': ['mcp__psy__*', 'Agent'],
                                'deny': ['WebSearch', 'WebFetch', 'Bash', 'PowerShell', 'Read', 'Write', 'Edit', 'MultiEdit', 'Glob', 'Grep', 'NotebookEdit']},
                'autoMemoryEnabled': False, 'disableBundledSkills': True,
                'claudeMdExcludes': [str(Path.home() / '.claude' / 'CLAUDE.md')]}
    write(run / 'mcp.json', mcp)
    write(run / 'settings.json', settings)
    session = str(uuid.uuid4())
    cmd = [str(CLAUDE), '-p', 'Begin the study.', '--output-format', 'stream-json', '--verbose',
           '--append-system-prompt-file', str(system_main),
           '--append-subagent-system-prompt-file', str(system_sub),
           '--model', 'deepseek-flash', '--effort', 'low', '--session-id', session,
           '--restricted', '--disable-slash-commands', '--strict-mcp-config', '--mcp-config', str(run / 'mcp.json'),
           '--settings', str(run / 'settings.json'), '--tools', 'Agent', '--permission-prompts', 'none',
           '--disallowedTools', 'WebSearch', 'WebFetch']
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('ANTHROPIC', 'CLAUDE', 'GROUPCHAT'))}
    config_dir = WORK_BASE / run_id / 'claude-config'
    config_dir.mkdir(parents=True)
    from psych_agent.application import credential
    own = {'GROUPCHAT_OFF': '1', 'CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH': '3', 'CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS': '4',
           'CLAUDE_CONFIG_DIR': str(config_dir), 'ANTHROPIC_BASE_URL': 'https://api.deepseek.com/anthropic',
           'ANTHROPIC_API_KEY': credential('deepseek'), 'ANTHROPIC_MODEL': 'deepseek-flash', 'CLAUDE_CODE_SUBAGENT_MODEL': 'deepseek-flash',
           'DEEPSEEK_API_KEY': credential('deepseek'), 'MCP_TIMEOUT': '120000', 'MCP_TOOL_TIMEOUT': '900000',
           **{f'ANTHROPIC_DEFAULT_{m}_MODEL': 'deepseek-flash' for m in ('OPUS', 'SONNET', 'HAIKU', 'FABLE')}}
    env.update(own)
    meta = {'run_id': run_id, 'session_id': session, 'projects_dir': str(config_dir / 'projects'), 'workspace': str(workspace),
            'target': targets.NAME, 'psy_env': {k: v for k, v in os.environ.items() if k.startswith('PSY_')}, 'budget_cny': args.budget_cny, 'model': 'deepseek-flash', 'effort': 'low', 'review': not args.no_review, 'person_splits': person_splits,
            'docs': str(docs),
            'claude_version': subprocess.run([str(CLAUDE), '--version'], capture_output=True, text=True).stdout.strip(),
            'command': cmd, 'env_set': {k: ('<secret>' if 'KEY' in k else v) for k, v in own.items()}}
    write(run / 'run.json', meta)
    return run, workspace, cmd, env, meta


def launch(run, workspace, cmd, env, meta, args):
    biller = Biller('deepseek', meta['session_id'], 7.2, time.time(), meta['projects_dir'])
    started = now()
    with (run / 'stream.jsonl').open('wb') as out, (run / 'stderr.log').open('wb') as err:
        proc = subprocess.Popen(cmd, cwd=workspace, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL, **POPEN)
        write(run / 'status.json', {'pid': proc.pid, 'started': started, 'state': 'running'})
        stop_reason = None
        while proc.poll() is None:
            time.sleep(5)
            bill = biller.scan()
            with (run / 'cost.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'time': now(), **bill}, ensure_ascii=False) + '\n')
            if bill['cny'] is not None and bill['cny'] >= args.budget_cny:
                stop_reason = 'budget_exhausted'
                kill_tree(proc.pid)
                break
            if (run / 'stop-request.json').exists():
                stop_reason = 'manual_stop'
                kill_tree(proc.pid)
                break
        proc.wait()
    final = biller.scan()
    result = None
    for line in (run / 'stream.jsonl').read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get('type') == 'result':
            result = row
    reviews = (run / 'env' / 'reviews.jsonl')
    review_cny = sum((json.loads(l).get('cny') or 0) for l in reviews.read_text(encoding='utf-8').splitlines()) if reviews.exists() else 0.0
    status = {'pid': proc.pid, 'started': started, 'ended': now(), 'exit_code': proc.returncode,
              'stop_reason': stop_reason or ('finished' if result and not result.get('is_error') else 'ended_without_result'),
              'finished_by_tool': (run / 'env' / 'finished.json').exists(),
              'researcher_bill': final, 'review_cny': round(review_cny, 4),
              'harness_result': {k: result.get(k) for k in ('num_turns', 'terminal_reason', 'subtype', 'is_error')} if result else None}
    write(run / 'status.json', status)
    print(json.dumps({'run': str(run), 'stop_reason': status['stop_reason'], 'bill': final, 'review_cny': status['review_cny']}, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budget-cny', type=float, default=10.0)
    p.add_argument('--no-review', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--docs', default=str(HERE / 'docs'), help='document directory: harness/docs (current) or a frozen variant such as harness/docs-v1')
    args = p.parse_args()
    run, workspace, cmd, env, meta = build(args)
    if args.dry_run:
        print(json.dumps({'run': str(run), 'command': cmd, 'env_set': meta['env_set']}, ensure_ascii=False, indent=1))
        return
    launch(run, workspace, cmd, env, meta, args)


if __name__ == '__main__':
    main()
