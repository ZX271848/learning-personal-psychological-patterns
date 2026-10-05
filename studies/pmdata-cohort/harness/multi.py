"""Multi-researcher cohort study: one researcher per condition.

The root researcher studies all days and registers root cards (as many facets as the evidence supports). Then,
for every registered node and each of its sides with enough people, a condition researcher with a FRESH context
studies mechanisms inside that side and registers cards under it; their cards open conditions in turn, to a
depth cap. Researchers share the measurement library and the tree store (one writes at a time) and read the
same documents; none inherits another's conversation, and a condition researcher sees only the path above its
condition and the nodes inside it. Freeze and validation happen afterwards, once, on the whole forest:
freeze_validate.py <run_id>.

    <python> -X utf8 harness/multi.py [--budget-cny 10] [--parallel 1] [--docs harness/docs] [--dry-run]
    <python> -X utf8 harness/multi.py --resume <run_id>   # after an interruption: researchers that did not end are resumed
                                                          # in their own Claude Code session, then the frontier continues

Runs live in <study>/runs/multi-<stamp>/: env/ (shared store), roles/<role>/ (one Claude Code session each:
stream.jsonl, stderr.log, cost.jsonl, system-main.md, mcp.json, settings.json), roles.jsonl, status.json.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(HERE))

def _target_from_run(argv, flag=None):
    """Before anything reads PSY_TARGET: an existing run's target, recorded in its run.json, decides it."""
    run_id = None
    if flag and flag in argv and argv.index(flag) + 1 < len(argv):
        run_id = argv[argv.index(flag) + 1]
    elif flag is None:
        run_id = next((a for a in argv[1:] if not a.startswith('-')), None)
    if run_id:
        meta = Path(__file__).resolve().parents[1] / 'runs' / run_id / 'run.json'
        if meta.exists():
            target = json.loads(meta.read_text(encoding='utf-8')).get('target', 'stress')
            if os.environ.get('PSY_TARGET', target) != target:
                raise SystemExit(f'run {run_id} studies {target}; PSY_TARGET says {os.environ["PSY_TARGET"]}')
            os.environ['PSY_TARGET'] = target
            for key, value in (json.loads(meta.read_text(encoding='utf-8')).get('psy_env') or {}).items():
                os.environ.setdefault(key, value)     # the switches the run was started with


_target_from_run(sys.argv, '--resume')
from cohort_env import Cohort, K_MIN_USERS, MIN_GROUP_DAYS, PERSONALIZATION  # noqa: E402
import targets  # noqa: E402
from mcp_server import render_doc  # noqa: E402
from run import Biller, CLAUDE, DATA, POPEN, PYTHON, WORK_BASE, kill_tree, now, write  # noqa: E402

RESUME_PROMPT = ('Your session was interrupted by a restart of the harness; nothing you saved or registered was lost and your allowance '
                 'is unchanged. Continue your part of the study where you stopped (view_tree shows the current state) and call finish '
                 'when it is done.')


def lines(path):
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


DEFAULTS = {'max_nodes': 200, 'root_allowance': 50, 'condition_allowance': 25, 'depth': 3, 'parallel': 1, 'workers': 4, 'both_sides': True,
            'role_budget_cny': 2.0}


class Study:
    def __init__(self, args):
        self.args = args
        self.settings = json.loads((STUDY / 'settings.json').read_text(encoding='utf-8'))
        self.multi = {**DEFAULTS, **(self.settings.get('multi') or {})}
        self.person_splits = bool(self.settings.get('person_splits', False))
        self.lock = threading.Lock()
        self.spent = 0.0
        self.roles = []
        self.assigned = set()                 # (node_id, side) already given to a researcher or found too small
        self.pending = []                     # roles to resume (an interrupted study)
        from psych_agent.application import credential
        self.key = credential('deepseek')
        if args.resume:
            self.run_id = args.resume
            self.run = STUDY / 'runs' / self.run_id
            self.env_dir = self.run / 'env'
            if (self.env_dir / '.lock').is_dir():  # nothing runs while a study is being resumed: a lock left over is stale
                (self.env_dir / '.lock').rmdir()
            meta = json.loads((self.run / 'run.json').read_text(encoding='utf-8'))
            self.docs = Path(meta['docs'])
            self.multi = meta['multi']
            self.person_splits = meta['person_splits']
            rows = lines(self.run / 'roles.jsonl')
            self.roles = [r for r in rows if r.get('role')]
            self.spent = sum(r.get('cny') or 0.0 for r in self.roles)
            self.assigned |= {tuple(r['scope']) for r in rows if r.get('scope')}
            done = {r['role'] for r in self.roles}
            for d in sorted((self.run / 'roles').iterdir(), key=lambda d: d.stat().st_ctime):
                role = json.loads((d / 'role.json').read_text(encoding='utf-8'))
                if role['scope']:
                    self.assigned.add(tuple(role['scope']))
                if d.name in done:
                    continue
                if (self.env_dir / f'finished-{d.name}.json').exists():
                    bill = Biller('deepseek', role['session_id'], 7.2, 0, Path(role['projects_dir'])).scan()
                    row = {'role': d.name, 'scope': role['scope'], 'resumed': False, 'started': None, 'ended': now(), 'exit_code': None,
                           'stop_reason': 'finished (recorded at resume)', 'cny': bill['cny'], 'messages': bill['messages']}
                    self.roles.append(row)
                    self.spent += bill['cny'] or 0.0
                    with (self.run / 'roles.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(row, ensure_ascii=False) + chr(10))
                    continue
                self.pending.append((d.name, tuple(role['scope']) if role['scope'] else None))
            meta.setdefault('resumed', []).append({'time': now(), 'pending': [r for r, _ in self.pending], 'spent_before': round(self.spent, 4)})
            write(self.run / 'run.json', meta)
            return
        self.docs = Path(args.docs).resolve()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = '-'.join(['multi'] + ([] if PERSONALIZATION else ['shared']) + ([] if targets.NAME == 'stress' else [targets.NAME]) + [stamp])
        self.run = STUDY / 'runs' / self.run_id
        self.env_dir = self.run / 'env'
        self.env_dir.mkdir(parents=True, exist_ok=False)
        (self.run / 'roles').mkdir()
        write(self.run / 'run.json', {'run_id': self.run_id, 'target': targets.NAME,
                                      'psy_env': {k: v for k, v in os.environ.items() if k in ('PSY_PERSONALIZATION', 'PSY_MIN_LABEL_DAYS', 'PSY_MIN_GROUP_DAYS', 'PSY_MAX_NODES')}, 'docs': str(self.docs), 'person_splits': self.person_splits, 'multi': self.multi,
                                      'budget_cny': args.budget_cny, 'parallel': args.parallel, 'model': 'deepseek-flash', 'effort': 'low',
                                      'review': not args.no_review,
                                      'claude_version': subprocess.run([str(CLAUDE), '--version'], capture_output=True, text=True).stdout.strip()})

    # ------------------------------------------------------------ one researcher
    def build(self, role, scope):
        role_dir = self.run / 'roles' / role
        role_dir.mkdir()
        workspace = WORK_BASE / self.run_id / role / 'workspace'
        config_dir = WORK_BASE / self.run_id / role / 'claude-config'
        workspace.mkdir(parents=True)
        config_dir.mkdir(parents=True)
        allowance = self.multi['condition_allowance'] if scope else self.multi['root_allowance']
        server_args = ['-X', 'utf8', str(HERE / 'mcp_server.py'), '--env', str(self.env_dir), '--data', str(DATA), '--docs', str(self.docs),
                       '--role', role, '--allowance', str(allowance), '--workers', str(self.multi['workers'])]
        if scope:
            server_args += ['--parent', scope[0], '--side', scope[1]]
        if not self.person_splits:
            server_args.append('--no-person-splits')
        if self.args.no_review:
            server_args.append('--no-review')
        write(role_dir / 'mcp.json', {'mcpServers': {'psy': {'type': 'stdio', 'command': str(PYTHON), 'args': server_args}}})
        write(role_dir / 'settings.json', {'permissions': {'allow': ['mcp__psy__*', 'Agent'],
                                                           'deny': ['WebSearch', 'WebFetch', 'Bash', 'PowerShell', 'Read', 'Write', 'Edit', 'MultiEdit', 'Glob', 'Grep', 'NotebookEdit']},
                                           'autoMemoryEnabled': False, 'disableBundledSkills': True,
                                           'claudeMdExcludes': [str(Path.home() / '.claude' / 'CLAUDE.md')]})
        kind = 'condition' if scope else 'root'
        note = render_doc((self.docs / 'system-main.md').read_text(encoding='utf-8'), self.person_splits, kind)
        if scope:
            env = Cohort(self.env_dir, DATA, person_splits=self.person_splits, role=role, scope=scope)
            path = ' > '.join(f"{e['title']} [{e['side_you_are_in']}]" for e in env.describe_scope()['path'])
            note = (f'YOUR PART: you are the researcher of ONE situation of the tree: {path}. Everything you register applies inside '
                    f'it. read_doc "task" ends with the section "Your situation"; read it first.\n\n') + note
        else:
            note = ('YOUR PART: you are the researcher of the ROOT level (all days). Other researchers will study the sides of your '
                    'cards after you finish.\n\n') + note
        (role_dir / 'system-main.md').write_text(note, encoding='utf-8')
        (role_dir / 'system-subagent.md').write_text(render_doc((self.docs / 'system-subagent.md').read_text(encoding='utf-8'), self.person_splits),
                                                     encoding='utf-8')
        session = str(uuid.uuid4())
        cmd = [str(CLAUDE), '-p', 'Begin the study.', '--output-format', 'stream-json', '--verbose',
               '--append-system-prompt-file', str(role_dir / 'system-main.md'),
               '--append-subagent-system-prompt-file', str(role_dir / 'system-subagent.md'),
               '--model', 'deepseek-flash', '--effort', 'low', '--session-id', session,
               '--restricted', '--disable-slash-commands', '--strict-mcp-config', '--mcp-config', str(role_dir / 'mcp.json'),
               '--settings', str(role_dir / 'settings.json'), '--tools', 'Agent', '--permission-prompts', 'none',
               '--disallowedTools', 'WebSearch', 'WebFetch']
        env = self.process_env(config_dir)
        write(role_dir / 'role.json', {'role': role, 'scope': scope, 'allowance': allowance, 'session_id': session, 'command': cmd,
                                       'projects_dir': str(config_dir / 'projects'), 'workspace': str(workspace)})
        return role_dir, workspace, cmd, env, session, config_dir / 'projects'

    def process_env(self, config_dir):
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('ANTHROPIC', 'CLAUDE', 'GROUPCHAT'))}
        env.update({'GROUPCHAT_OFF': '1', 'CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH': '3', 'CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS': '2',
                    'CLAUDE_CONFIG_DIR': str(config_dir), 'ANTHROPIC_BASE_URL': 'https://api.deepseek.com/anthropic',
                    'ANTHROPIC_API_KEY': self.key, 'ANTHROPIC_MODEL': 'deepseek-flash', 'CLAUDE_CODE_SUBAGENT_MODEL': 'deepseek-flash',
                    'DEEPSEEK_API_KEY': self.key, 'MCP_TIMEOUT': '120000', 'MCP_TOOL_TIMEOUT': '900000', 'PSY_WORKERS': str(self.multi['workers']),
                    'PSY_MAX_NODES': str(self.multi.get('max_nodes', 200)),
                    **{f'ANTHROPIC_DEFAULT_{m}_MODEL': 'deepseek-flash' for m in ('OPUS', 'SONNET', 'HAIKU', 'FABLE')}})
        return env

    def launch(self, role, scope, resume=False):
        if resume:                            # the same Claude Code session, its transcript and its allowance continue
            role_dir = self.run / 'roles' / role
            meta = json.loads((role_dir / 'role.json').read_text(encoding='utf-8'))
            cmd = list(meta['command'])
            cmd[cmd.index('-p') + 1] = RESUME_PROMPT
            cmd[cmd.index('--session-id')] = '--resume'
            session, projects, workspace = meta['session_id'], Path(meta['projects_dir']), Path(meta['workspace'])
            env = self.process_env(projects.parent)
        else:
            role_dir, workspace, cmd, env, session, projects = self.build(role, scope)
        # a resumed role is billed from its whole transcript (the earlier part was never counted in self.spent)
        biller = Biller('deepseek', session, 7.2, time.time() - (10 ** 7 if resume else 0), projects)
        started = now()
        stop_reason = None
        mode = 'ab' if resume else 'wb'
        with (role_dir / 'stream.jsonl').open(mode) as out, (role_dir / 'stderr.log').open(mode) as err:
            proc = subprocess.Popen(cmd, cwd=workspace, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL, **POPEN)
            last = 0.0
            while proc.poll() is None:
                time.sleep(5)
                bill = biller.scan()
                with (role_dir / 'cost.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'time': now(), **bill}, ensure_ascii=False) + '\n')
                cny = bill['cny'] or 0.0
                with self.lock:
                    self.spent += cny - last
                    last = cny
                    over = self.spent + self.review_cny() >= self.args.budget_cny
                if cny >= self.multi['role_budget_cny'] or over or (self.run / 'stop-request.json').exists():
                    stop_reason = 'role_budget' if cny >= self.multi['role_budget_cny'] else ('budget_exhausted' if over else 'manual_stop')
                    kill_tree(proc.pid)
                    break
            proc.wait()
        final = biller.scan()
        with self.lock:
            self.spent += (final['cny'] or 0.0) - last
        finished = (self.env_dir / f'finished-{role}.json').exists()
        row = {'role': role, 'scope': scope, 'resumed': resume, 'started': started, 'ended': now(), 'exit_code': proc.returncode,
               'stop_reason': stop_reason or ('finished' if finished else 'ended_without_finish'), 'cny': final['cny'], 'messages': final['messages']}
        with self.lock:
            self.roles.append(row)
            with (self.run / 'roles.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            self.status('running')
        return row

    # ------------------------------------------------------------ the frontier
    def frontier(self):
        """Conditions that have no researcher yet: each side of each node within the depth cap with enough people."""
        env = Cohort(self.env_dir, DATA, person_splits=self.person_splits)
        out = []
        for node in sorted(env.tree['nodes'].values(), key=lambda n: env.depth(n['id'])):
            if env.depth(node['id']) >= self.multi['depth']:
                continue
            for side in ('low', 'high'):
                key = (node['id'], side)
                if key in self.assigned:
                    continue
                if not self.multi['both_sides'] and node['card'].get('unit', 'day') == 'day' and side != node['card']['higher_stress_side']:
                    self.assigned.add(key)
                    continue
                people = sum(len(env.condition_rows(p, 'train', node['id'], side)) >= 2 * MIN_GROUP_DAYS for p in env.participants)
                self.assigned.add(key)
                if people >= K_MIN_USERS:
                    out.append((f"c{env.depth(node['id']) + 1}-{node['id'][-6:]}-{side}", key))
                else:
                    with (self.run / 'roles.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps({'role': None, 'scope': key, 'skipped': f'{people} participants with enough days'}) + '\n')
        return out

    def review_cny(self):
        return sum(r.get('cny') or 0.0 for r in lines(self.env_dir / 'reviews.jsonl'))

    def status(self, state):
        review_cny = self.review_cny()
        write(self.run / 'status.json', {'state': state, 'run_id': self.run_id, 'researcher_cny': round(self.spent, 4), 'review_cny': round(review_cny, 4),
                                         'roles_done': len(self.roles), 'roles': self.roles, 'updated': now()})

    def main(self):
        if self.args.resume:
            queue = [(role, scope, True) for role, scope in self.pending] or [(r, sc, False) for r, sc in self.frontier()]
        else:
            queue = [('root', None, False)]
        running = {}
        with ThreadPoolExecutor(max_workers=max(1, self.args.parallel)) as pool:
            while queue or running:
                while queue and len(running) < max(1, self.args.parallel) and self.spent + self.review_cny() < self.args.budget_cny:
                    role, scope, resume = queue.pop(0)
                    running[pool.submit(self.launch, role, scope, resume)] = role
                if not running:
                    break
                done, _ = wait(list(running), return_when=FIRST_COMPLETED)
                for fut in done:
                    running.pop(fut)
                    fut.result()
                    queue.extend((r, sc, False) for r, sc in self.frontier())
                if (self.run / 'stop-request.json').exists():
                    break
        self.status('finished' if self.spent + self.review_cny() < self.args.budget_cny else 'budget_exhausted')
        print(json.dumps({'run': str(self.run), 'roles': len(self.roles), 'researcher_cny': round(self.spent, 4),
                          'state': json.loads((self.run / 'status.json').read_text(encoding='utf-8'))['state']}, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budget-cny', type=float, default=10.0)
    p.add_argument('--parallel', type=int, default=None, help='researchers at a time (default settings.multi.parallel, 1)')
    p.add_argument('--docs', default=str(HERE / 'docs'))
    p.add_argument('--no-review', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='build the root researcher\'s command and print it; launch nothing')
    p.add_argument('--resume', default=None, help='run_id of an interrupted multi-researcher study to continue')
    args = p.parse_args()
    study = Study(args)
    if args.parallel is None:
        args.parallel = int(study.multi['parallel'])
    if args.dry_run:
        role_dir, workspace, cmd, env, session, projects = study.build('root', None)
        print(json.dumps({'run': str(study.run), 'command': cmd, 'multi': study.multi}, ensure_ascii=False, indent=1))
        return
    study.main()


if __name__ == '__main__':
    main()
