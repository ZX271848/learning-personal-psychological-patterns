"""Local-only observability. Never enters prompts, caches, decisions or budgets."""
from __future__ import annotations

import json
import gzip
import os
from pathlib import Path
import re
import threading
import time
import uuid

_lock = threading.RLock()
_cache = {}
ROLES = ('pi', 'supplement', 'refine', 'replace', 'unify', 'feature', 'review', 'validate', 'model', 'controller')


def enabled():
    return os.environ.get('PSYCH_AGENT_LIVE') == '1'


def root_for(client):
    parent = getattr(client, 'parent', client)
    path = getattr(parent, 'log_path', None)
    return Path(path).parent if isinstance(path, (str, Path)) else None


def role_for(purpose, scope=None):
    if purpose == 'matcher': return 'validate'
    if purpose == 'admission': return 'review'
    if purpose.startswith('feature'): return 'feature'
    if purpose in ('pi', 'council_pi'): return 'pi'
    for role in ('supplement', 'refine', 'replace', 'unify'):
        if role in purpose or role in str(getattr(scope, 'name', '')):
            return role
    return 'controller'


def emit(client, event, **fields):
    """Display failure must never fail or retry paid learning work."""
    if not enabled(): return
    root = root_for(client)
    if root is None: return
    row = {'id': uuid.uuid4().hex, 'time': time.time(), 'event': event, **fields}
    try:
        with _lock:
            root.mkdir(parents=True, exist_ok=True)
            with (root / 'live-events.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
    except (OSError, ValueError, TypeError):
        pass


def flow(client, source, target, label, detail='', *, kind='feedback', round=None):
    if source not in ROLES or target not in ROLES: return
    emit(client, 'flow', source=source, target=target, label=label,
         detail=detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str),
         kind=kind, round=round)


def call_tool(client, role, name, arguments, handler):
    if not enabled():
        return handler(arguments)
    ident = uuid.uuid4().hex
    emit(client, 'tool_start', role=role, tool=name, task_id=ident, arguments=arguments)
    try:
        result = handler(arguments)
    except Exception as exc:
        emit(client, 'tool_end', role=role, tool=name, task_id=ident, error=str(exc)[:1500])
        raise
    try:
        preview=json.dumps(result, ensure_ascii=False, default=str)[:24000]
    except (ValueError, TypeError):
        preview='工具已完成；无法生成显示预览。'
    emit(client, 'tool_end', role=role, tool=name, task_id=ident, result_preview=preview)
    return result


class StreamError(ValueError):
    def __init__(self, message, usage=None):
        super().__init__(message)
        self.usage = usage or {}


def read_completion(response, on_delta):
    """Assemble OpenAI-compatible SSE without changing model/tool semantics.

    An unfinished stream is an error, never a valid partial action. Usage remains
    available even if the stream fails after its usage frame.
    """
    message = {'role': 'assistant', 'content': ''}
    calls, usage, finish, done = {}, {}, None, False
    pending = []

    def consume(data):
        nonlocal usage, finish, done
        if data.strip() == '[DONE]':
            done = True
            return
        chunk = json.loads(data)
        if chunk.get('error'): raise StreamError('Provider stream reported an error', usage)
        if isinstance(chunk.get('usage'), dict): usage = chunk['usage']
        for choice in chunk.get('choices') or []:
            if choice.get('index', 0) != 0: continue
            if choice.get('finish_reason') is not None: finish = choice['finish_reason']
            delta = choice.get('delta') or {}
            for key in ('reasoning_content', 'content'):
                value = delta.get(key)
                if isinstance(value, str) and value:
                    message[key] = message.get(key, '') + value
                    on_delta(key, value)
            for item in delta.get('tool_calls') or []:
                idx = item.get('index', 0)
                tool = calls.setdefault(idx, {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                if item.get('id'): tool['id'] += item['id']
                if item.get('type'): tool['type'] = item['type']
                for key in ('name', 'arguments'):
                    value = (item.get('function') or {}).get(key)
                    if isinstance(value, str) and value:
                        tool['function'][key] += value
                        on_delta('tool_' + key, value)
    try:
        for raw in response:
            line = raw.decode('utf-8').rstrip('\r\n')
            if line.startswith('data:'): pending.append(line[5:].lstrip(' '))
            elif not line and pending:
                consume('\n'.join(pending)); pending = []
                if done: break
        if pending and not done: consume('\n'.join(pending))
        if not done or finish is None: raise StreamError('Incomplete provider stream', usage)
    except StreamError:
        raise
    except Exception as exc:
        raise StreamError('Provider stream decoding failed', usage) from exc
    if calls: message['tool_calls'] = [calls[k] for k in sorted(calls)]
    return {'choices': [{'message': message, 'finish_reason': finish}], 'usage': usage}


class LiveCompletion:
    def __init__(self, client, scope, purpose, call_id, body=None):
        self.client, self.role = client, role_for(purpose, scope)
        self.request_id = uuid.uuid4().hex
        self.scope = getattr(scope, 'name', '')
        self.base = {'request_id': self.request_id, 'role': self.role, 'scope': self.scope,
                     'purpose': purpose, 'call_id': call_id}
        self.pending, self.last = {}, time.monotonic()
        # Exact wire body, never authorization headers. Local viewing only.
        # Compression keeps long repeated prefixes out of the event journal.
        root = root_for(client)
        if root is not None and body is not None:
            try:
                folder = root / 'live-contexts'
                folder.mkdir(parents=True, exist_ok=True)
                with gzip.open(folder / (self.request_id + '.json.gz'), 'wt', encoding='utf-8') as f:
                    json.dump({'version': 1, 'role': self.role, 'scope': self.scope,
                               'time': time.time(), 'request_id': self.request_id, 'request': body}, f, ensure_ascii=False)
            except (OSError, ValueError, TypeError):
                pass
        emit(client, 'generation_start', **self.base, pid=os.getpid())

    def delta(self, channel, text):
        self.pending[channel] = self.pending.get(channel, '') + text
        if time.monotonic() - self.last > .15 or sum(map(len, self.pending.values())) >= 2000:
            self.flush()

    def flush(self):
        if self.pending:
            emit(self.client, 'generation_delta', **self.base, chunks=self.pending)
            self.pending = {}
        self.last = time.monotonic()

    def finish(self, error, usage):
        self.flush()
        emit(self.client, 'generation_end', **self.base, error=error, usage=usage)


def tail_events(path, cursor=0, limit=512_000):
    """Byte cursor; bounded initial history, safe around partial concurrent writes."""
    try:
        with Path(path).open('rb') as f:
            size = f.seek(0, 2)
            reset = cursor > size or cursor < 0
            cursor = 0 if reset else cursor
            start = max(cursor, size-limit) if not cursor else cursor
            f.seek(start)
            if start and start != cursor: f.readline()
            rows = []
            while f.tell() < size and f.tell()-start < limit:
                at = f.tell(); line = f.readline()
                if not line.endswith(b'\n'):
                    f.seek(at); break
                try:
                    row = json.loads(line)
                    if isinstance(row, dict): rows.append(row)
                except (ValueError, UnicodeError): pass
            return {'events': rows, 'cursor': f.tell(), 'reset': reset, 'has_more': f.tell() < size}
    except OSError:
        return {'events': [], 'cursor': 0, 'reset': cursor != 0, 'has_more': False}


def model_cards(directory, state):
    """Read saved claim-level learning evidence only; never open test reports."""
    from .dashboard import read
    fields = ('id', 'explanation', 'portrait', 'direction', 'polarity', 'kind', 'aim', 'feature_ids')
    cards = {h['id']: {**{k: h.get(k) for k in fields}, 'training': None, 'validation': None}
             for h in state.get('model', []) if isinstance(h, dict) and h.get('id')}
    metric_fields = ('n_labeled', 'n_matched', 'claim_support_count', 'claim_oppose_count',
                     'claim_rate', 'claim_base_rate', 'claim_excess', 'claim_lift',
                     'signed_mi', 'status', 'fit_counts')

    def attach(hid, scope, value, round_number, source, total=None):
        card = cards.get(hid)
        if not card or not isinstance(value, dict):
            return
        if (value.get('direction') != card['direction'] or
                value.get('polarity', 'support') != (card['polarity'] or 'support')):
            return
        if value.get('status') == 'incomplete':
            return
        previous = card[scope]
        if previous and previous['round'] > round_number:
            return
        metrics = {k: value.get(k) for k in metric_fields}
        if metrics['n_labeled'] is None:
            metrics['n_labeled'] = total
        counts = value.get('matched_counts')
        if metrics['claim_support_count'] is None and isinstance(counts, dict):
            count = counts.get(card['direction'])
            matched = metrics['n_matched']
            if isinstance(count, int) and isinstance(matched, int):
                support = matched - count if card['polarity'] == 'exclude' else count
                metrics.update(claim_support_count=support, claim_oppose_count=matched-support)
        card[scope] = {**metrics, 'round': round_number, 'source': source}

    # Only this protocol guarantees the admission table is training-only.
    if state.get('task_context', {}).get('learning_data_protocol') == 'training-search-pi-reflection-v1':
        for row in state.get('rounds', []):
            gate = (row.get('statistical_gate') or {}).get('final') or {}
            if gate.get('complete') is not True:
                continue
            for hid, metrics in gate.get('by_hypothesis', {}).items():
                attach(hid, 'training', metrics, row.get('round', 0), '本轮最终准入表')
    for path in sorted((directory / 'pi-stages').glob('round-*-evidence.json')):
        if path.resolve().parent != (directory / 'pi-stages').resolve():
            continue
        match = re.fullmatch(r'round-(\d+)-evidence\.json', path.name)
        if not match:
            continue
        package = read(path, {})
        if (package.get('identity') or {}).get('version') != 'training-search-pi-reflection-v1':
            continue
        evidence = package.get('evidence') or {}
        for source_scope, scope in (('training', 'training'), ('reflection', 'validation')):
            split = evidence.get(source_scope) or {}
            if split.get('scope') != source_scope:
                continue
            for claim in split.get('claims', []):
                attach(claim.get('hypothesis_id'), scope, claim, int(match.group(1)),
                       'PI 阶段评估', (split.get('background') or {}).get('n'))
    return list(cards.values())


def workbench_snapshot(output, run, cursor=0):
    from .dashboard import read, _read_search_roles, _pi_view
    root = Path(output).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+', run or ''):
        raise ValueError('Invalid run')
    directory = (root / run).resolve()
    if not directory.is_relative_to(root):
        raise ValueError('Invalid run')
    key = str(directory)
    now = time.time()
    with _lock:
        cached = _cache.get(key)
        if cached is None or now - cached[0] > 4:
            state = read(directory/'checkpoint.json', {})
            status = read(directory/'status.json', {})
            roles = _read_search_roles(directory, state)
            summary = {'key': run, 'source': root.name, 'status': status.get('status', state.get('stop_reason') or ('running' if state else 'waiting')),
                       'completed_rounds': state.get('completed_rounds', 0),
                       'round': (state.get('active') or {}).get('round'), 'round_limit': state.get('round_limit', 20),
                       'model': [{k: h.get(k) for k in ('id','explanation','portrait','direction','polarity','kind')} for h in state.get('model', [])],
                       'model_cards': model_cards(directory, state),
                       'roles': roles, 'pi': state.get('research_governance') or _pi_view(state.get('pi_protocol')),
                       'pi_experience': state.get('pi_experience', []),
                       'legacy': not (directory/'live-events.jsonl').exists()}
            _cache[key] = (now, summary)
        else: summary = cached[1]
    result = tail_events(directory/'live-events.jsonl', cursor)
    return {**result, 'run': summary, 'server_time': now}


def load_context(output, run, role, request_id=None, offset=0, limit=10):
    """Exact request snapshot or explicitly labelled legacy saved context."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+', run or '') or role not in ROLES:
        raise ValueError('Invalid context selection')
    root = Path(output).resolve()
    directory = (root/run).resolve()
    if not directory.is_relative_to(root): raise ValueError('Invalid run')
    source, request, metadata = '', {}, {}
    if request_id:
        if not re.fullmatch(r'[a-f0-9]{32}', request_id): raise ValueError('Invalid request ID')
        path = directory/'live-contexts'/(request_id+'.json.gz')
        if not path.resolve().is_relative_to(directory): raise ValueError('Invalid context path')
        try:
            with gzip.open(path,'rt',encoding='utf-8') as f: record=json.load(f)
        except (OSError, ValueError):
            return {'available': False, 'note': '该请求未保存完整上下文快照。'}
        if record.get('role') != role: raise ValueError('Request belongs to another role')
        request = record['request']; source='exact_request'
        metadata={k:record.get(k) for k in ('role','scope','time','request_id')}
    elif role in ('supplement','refine','replace','unify'):
        path=directory/'roles'/role/Path(run)/'checkpoint.json'
        if not path.resolve().is_relative_to(directory): raise ValueError('Invalid role path')
        try: request={'messages':json.loads(path.read_text(encoding='utf-8')).get('messages',[])}
        except (OSError, ValueError): request={}
        source='saved_role_context'
    else:
        return {'available':False,'note':'该模块的旧记录没有保存完整请求上下文。新请求会自动记录；不使用摘要重建。'}
    messages=request.get('messages',[])
    offset=max(0,int(offset));limit=max(1,min(int(limit),30))
    return {'available':True,'source':source,'metadata':metadata,
            'note':('实际发送给模型的请求，包含请求时的系统指令、历史消息及工具定义。'
                    if source=='exact_request' else '旧实验持久化角色上下文：完整保存内容，但不是某次历史请求的精确快照；后续追加或压缩可能已经发生。'),
            'messages':messages[offset:offset+limit], 'total_messages':len(messages), 'offset':offset,
            'next_offset':offset+limit if offset+limit<len(messages) else None,
            'tools':request.get('tools',[]) if offset==0 else [],
            'parameters':{k:v for k,v in request.items() if k not in ('messages','tools')} if offset==0 else {}}
