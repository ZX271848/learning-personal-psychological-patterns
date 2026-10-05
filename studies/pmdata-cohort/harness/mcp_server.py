"""MCP stdio server for the cohort study: the researcher's only channel to data. Two groups of tools: observation
(look at pooled statistics, run free analyses) and mechanism (measurements and profiles, cards, the tree). Every
result is pooled over participants. Newline-delimited JSON-RPC 2.0."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cohort_env import Cohort, K_MIN_USERS, MAX_DEPTH, MAX_NODES, MIN_GROUP_DAYS, PERSONALIZATION, QUANTILES  # noqa: E402
from targets import render as render_target  # noqa: E402

DOCS = HERE / 'docs'
STR, INT, NUM, BOOL = {'type': 'string'}, {'type': 'integer'}, {'type': 'number'}, {'type': 'boolean'}
STRS = {'type': 'array', 'items': STR}
SCOPE_ARGS = {'parent_id': {**STR, 'description': 'Optional node ID; with side, restricts the condition to that side of the parent (every ancestor '
                                                  'condition applies: day nodes select days, person nodes select people).'},
              'side': {'type': 'string', 'enum': ['low', 'high'], 'description': 'Side of the parent\'s cut: "low" = at or below, "high" = above.'}}
INPUT_SCOPE = {'type': 'object', 'description': 'The fields your code reads, enforced: current_paths (on the day), history_paths (on the previous days), history_days (0..7).',
               'properties': {'current_paths': STRS, 'history_paths': STRS, 'history_days': INT}, 'required': ['current_paths', 'history_paths', 'history_days']}
ML = ('Besides math and statistics you may `import ml`: corr, spearman, quantile, quantile_of(xs, value) -> within-person position 0..1, rank, '
      'ols(X, y), logistic(X, y01), tree(X, y, max_depth<=2, min_leaf), mann_whitney(a, b).')
CARD = {'type': 'object', 'description': 'A day card (unit "day", default): a mechanism over days with a claim. A person card (unit "person"): '
                                         'a split of the people by a saved profile, with no claim; its children are studied within one side.',
        'properties': {
    'unit': {'type': 'string', 'enum': ['day', 'person'], 'description': 'Default "day".'},
    'title': STR, 'explanation': {**STR, 'description': 'Day card: the account. Person card: what the two kinds of people are and why the split matters.'},
    'kind': {'type': 'string', 'enum': ['natural', 'phenomenon'], 'description': 'Day cards only.'},
    'measurement_id': {**STR, 'description': 'Day cards: a saved measurement.'},
    'worse_side': {'type': 'string', 'enum': ['low', 'high'],
                   'description': 'Day cards: which side of each person\'s cut carries {{worse}} (the WORSE state): "low" = values at or below the cut, "high" = above.'},
    'profile_id': {**STR, 'description': 'Person cards: a saved profile.'},
    'cut': {'type': 'object', 'description': f'Day cards: {{"mode": "quantile", "candidates": [...]}} (per-person quantile chosen by cross-fitting; default '
                                              f'{list(QUANTILES)}) or {{"mode": "fixed", "value": v}} for a natural zero (0 for a deviation, 1 for a ratio). '
                                              'Person cards: {"mode": "quantile", "value": q} (q in 0.2..0.8 over the people in scope; default 0.5) '
                                              'or {"mode": "fixed", "value": v}.',
            'properties': {'mode': {'type': 'string', 'enum': ['quantile', 'fixed']}, 'candidates': {'type': 'array', 'items': NUM}, 'value': NUM},
            'required': ['mode']}},
    'required': ['title', 'explanation']}
MEASUREMENT = {'type': 'object', 'properties': {
    'name': STR, 'description': {**STR, 'description': 'Construct, window, aggregation, missing rule, and what theta means if fit is defined.'}, 'unit': STR,
    'code': {**STR, 'description': 'Python defining measure(observation, theta) -> one finite number or None, and optionally fit(rows) -> theta '
                                   '(a dict of at most 16 numbers or short strings) learned on one person\'s training rows '
                                   '({date, observation, label}) any way the sandbox allows. Without fit, theta is {}. theta may shape the ruler '
                                   '(reference, window, weighting, combination, scale, threshold); it may not change what is measured or flip its direction. ' + ML},
    'input_scope': INPUT_SCOPE,
    'parameters': {'type': 'object', 'additionalProperties': STR, 'description': 'theta keys -> one-line meaning, for pooled reporting.'}},
    'required': ['name', 'description', 'unit', 'code', 'input_scope']}
PROFILE = {'type': 'object', 'properties': {
    'name': STR, 'description': {**STR, 'description': 'What kind of person the number describes, the aggregation over their days, the missing rule.'},
    'unit': STR,
    'code': {**STR, 'description': 'Python defining profile(rows) -> one finite number or None for ONE person, from their training rows '
                                   '({date, observation (your input_scope), label}) inside the condition. It describes the person '
                                   '(a typical level, a variability, a share of days, a within-person association); it must keep a name. ' + ML},
    'input_scope': INPUT_SCOPE},
    'required': ['name', 'description', 'unit', 'code', 'input_scope']}
OBSERVE = {'type': 'object', 'properties': {
    'spec': {'type': 'object', 'properties': {'name': STR, 'description': STR,
             'code': {**STR, 'description': 'Python defining analyze(data) -> flat dict of numbers or short strings. data["rows"] are one person\'s '
                                            'training days: {date, observation (your input_scope), features {name: {"value": v}} for bindings, label '
                                            '({{scale}})}. The code may fit anything per person; return what you want pooled '
                                            '(a z, a correlation, a 0/1 flag whose pooled mean is a share, a threshold as a within-person quantile). ' + ML}},
             'required': ['name', 'description', 'code']},
    'input_scope': INPUT_SCOPE,
    'bindings': {'type': 'object', 'additionalProperties': STR, 'description': 'name -> measurement_id, at most 8 (optional).'},
    'include_labels': BOOL, 'params': {'type': 'object'},
    'by_profile': {**STR, 'description': 'Optional saved profile_id: the same outputs are also pooled within the people at or below the profile '
                                         'quantile by_quantile ("low") and above it ("high"), at least 5 people per group.'},
    'by_quantile': {**NUM, 'description': 'Quantile over people for by_profile (default 0.5).'},
    **SCOPE_ARGS}, 'required': ['spec']}
NESTED = {'spec', 'bindings', 'params', 'card', 'input_scope', 'cut', 'parameters', 'measurement_ids'}
QUERY_LIMIT = 100              # calls that return new pooled statistics, for the whole study
COUNTED = {'observe', 'screen', 'measurement_summary', 'save_measurement', 'save_profile', 'profile_summary', 'assess_card', 'create_node', 'revise_node'}

TOOLS = {
    # documents and inventory
    'read_doc': ('Read a document: "task" (what to deliver and how to work), "research-data" (data, observation format, time semantics), '
                 '"research-statistics" (observation, measurement and profile guidance).',
                 {'type': 'object', 'properties': {'name': {'enum': ['task', 'research-data', 'research-statistics']}}, 'required': ['name']}),
    'data_schema': ('Cohort inventory: participants, days per participant, target, split, observation format, field catalog, output policy.',
                    {'type': 'object', 'properties': {}}),
    # observation: look, pooled
    'observe': ('OBSERVATION. Run your analysis code on each participant\'s training days (optionally inside a condition) and get only pooled '
                'numbers back: per output key, mean, se, between-participant sd, median, share positive (or counts for strings); optionally '
                'also pooled within two groups of people split by a saved profile (by_profile). '
                'Use it to find leads, check strata and try personal fits freely before writing a measurement.', OBSERVE),
    'screen': ('OBSERVATION. Within-person rank association of saved measurements with {{noun}} on training days, pooled '
               '(positive = larger value, {{worse}}), with heterogeneity and the count of participants with the same sign.',
               {'type': 'object', 'properties': {'measurement_ids': {**STRS, 'maxItems': 20}}, 'required': ['measurement_ids']}),
    'measurement_summary': ('OBSERVATION. Pooled description of a saved measurement on training days: coverage (also by {{answer}}), '
                            'spread of participant medians, pooled class means, fitted parameters pooled.',
                            {'type': 'object', 'properties': {'measurement_id': STR}, 'required': ['measurement_id']}),
    'profile_summary': ('OBSERVATION. Distribution over people of a saved profile (quartiles over participants, how many have a value), '
                        'optionally inside a condition.', {'type': 'object', 'properties': {'profile_id': STR, **SCOPE_ARGS}, 'required': ['profile_id']}),
    # mechanism: measure, assess, register
    'save_measurement': ('MECHANISM. Save a measurement over days: measure(observation, theta) and optionally fit(rows). Validated in the sandbox '
                         'and dry-run on a few days; the same code saved twice returns the existing record.', MEASUREMENT),
    'save_profile': ('MECHANISM. Save a profile over people: profile(rows) -> one number per person from their training days. Validated and '
                     'dry-run; returns its distribution over participants. Used by person cards and by observe(by_profile).', PROFILE),
    'assess_card': ('MECHANISM. Read-only. Day card: fit each person\'s theta and cut by cross-fitting on their training days (in the condition) '
                    'and return the pooled cross-fitted evidence, quantiles chosen, parameters pooled, share of days without a value. '
                    'Person card: the profile distribution, the cut over people and the size of each side. Changes nothing.',
                    {'type': 'object', 'properties': {'card': CARD, **SCOPE_ARGS}, 'required': ['card']}),
    'create_node': (f'MECHANISM. Register a card in the tree (root level, or as a child on one side of a node) after a semantic review. Day and '
                    f'person nodes may be nested in any order. Maximum depth {MAX_DEPTH}, {MAX_NODES} nodes; a day node needs at least '
                    f'{K_MIN_USERS} participants with enough days ({MIN_GROUP_DAYS} per side); a person node needs at least {K_MIN_USERS} people per side.',
                    {'type': 'object', 'properties': {'card': CARD, **SCOPE_ARGS}, 'required': ['card']}),
    'revise_node': ('MECHANISM. Replace a node\'s card (same condition, same unit); descendants are refitted.',
                    {'type': 'object', 'properties': {'node_id': STR, 'card': CARD}, 'required': ['node_id', 'card']}),
    'delete_node': ('MECHANISM. Delete a node and its subtree.', {'type': 'object', 'properties': {'node_id': STR}, 'required': ['node_id']}),
    'view_tree': ('The tree: pooled cross-fitted training evidence per day node, side sizes per person node.', {'type': 'object', 'properties': {}}),
    'finish': ('End the study: the tree is frozen as it stands.', {'type': 'object', 'properties': {'note': STR}}),
}


ROLE_TAGS = {None: 'single', 'root': 'root', 'condition': 'condition'}


def render_doc(text, person_splits=True, role=None):
    """Keep the blocks of a document marked for this study (<!-- person-splits --> / <!-- day-only -->; <!-- single --> for
    the one-researcher study, <!-- root --> / <!-- condition --> for the multi-researcher roles) and drop the others;
    no marker reaches the researcher."""
    keep = {'person-splits' if person_splits else 'day-only', ROLE_TAGS[role], 'personal' if PERSONALIZATION else 'shared'}
    drop = {'person-splits', 'day-only', 'single', 'root', 'condition', 'personal', 'shared'} - keep
    for tag in drop:
        text = re.sub(rf'^[ \t]*<!-- {tag} -->.*?<!-- /{tag} -->[ \t]*\n?', '', text, flags=re.S | re.M)
        text = re.sub(rf'<!-- {tag} -->.*?<!-- /{tag} -->', '', text, flags=re.S)
    for tag in keep:
        text = re.sub(rf'^[ \t]*<!-- /?{tag} -->[ \t]*\n', '', text, flags=re.M)
        text = re.sub(rf'<!-- /?{tag} -->', '', text)
    return render_target(text)


def _render_all(value):
    if isinstance(value, str):
        return render_target(value)
    if isinstance(value, dict):
        return {k: _render_all(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_render_all(v) for v in value)
    return value


def _shared_rules(tools):
    """The ablation's tool table: no fit(rows), a card's cut is one fixed value shared by everyone."""
    out = {}
    cut = {'type': 'object', 'description': '{"mode": "fixed", "value": v}: one threshold shared by everyone, a natural zero (0 for a deviation, '
                                            '1 for a ratio) or a value you take from pooled summaries.',
           'properties': {'mode': {'type': 'string', 'enum': ['fixed']}, 'value': NUM}, 'required': ['mode', 'value']}
    for name, (desc, schema) in tools.items():
        props = {k: dict(v) if isinstance(v, dict) else v for k, v in (schema.get('properties') or {}).items()}
        if 'card' in props:
            card = dict(props['card']); cprops = dict(card.get('properties') or {})
            cprops['cut'] = cut
            card['properties'] = cprops
            props['card'] = card
        if name == 'save_measurement':
            desc = ('MECHANISM. Save a measurement over days: measure(observation, theta), with theta = {} (there is no fit in this study). '
                    'Validated in the sandbox and dry-run on a few days; the same code saved twice returns the existing record.')
            props['code'] = {**STR, 'description': 'Python defining measure(observation, theta) -> one finite number or None; theta is always {} '
                                                   '(no fit(rows) in this study). ' + ML}
            props['description'] = {**STR, 'description': 'Construct, window, aggregation, missing rule.'}
            props.pop('parameters', None)
        if name == 'assess_card':
            desc = ('MECHANISM. Read-only: apply the card\'s shared cut to each person\'s training days (in the condition) and return the '
                    'pooled training evidence and the share of days without a value. Changes nothing.')
        out[name] = (desc, {**schema, 'properties': props})
    return out


def build_tools(person_splits, scoped=False):
    """The tool table: with person splits as defined above, or day nodes only (no profiles, day cards only); for a
    condition researcher, create_node is described as placing cards inside its condition; shared rules only when
    PSY_PERSONALIZATION=off."""
    tools = _build_tools(person_splits)
    if not PERSONALIZATION:
        tools = _shared_rules(tools)
    if scoped:
        desc, schema = tools['create_node']
        tools = {**tools, 'create_node': ('MECHANISM. Register a card INSIDE YOUR CONDITION after a semantic review: omit parent_id and side and the '
                                          'harness places it under your condition; give them only to nest under a node you registered yourself. ' + desc,
                                          schema)}
    return tools


def _build_tools(person_splits):
    if person_splits:
        return TOOLS
    card = {'type': 'object', 'properties': {k: v for k, v in CARD['properties'].items() if k not in ('unit', 'profile_id')},
            'required': ['title', 'kind', 'explanation', 'measurement_id', 'worse_side']}
    card['properties'].update({
        'explanation': {**STR, 'description': 'The account.'},
        'kind': {'type': 'string', 'enum': ['natural', 'phenomenon']},
        'measurement_id': {**STR, 'description': 'A saved measurement.'},
        'worse_side': {'type': 'string', 'enum': ['low', 'high'],
                       'description': 'Which side of each person\'s cut carries {{worse}} (the WORSE state): "low" = values at or below the cut, "high" = above.'},
        'cut': {**CARD['properties']['cut'], 'description': f'{{"mode": "quantile", "candidates": [...]}} (per-person quantile chosen by cross-fitting; '
                                                             f'default {list(QUANTILES)}) or {{"mode": "fixed", "value": v}} for a natural zero (0 for a deviation, 1 for a ratio).'}})
    scope_desc = 'Optional node ID; with side, restricts the days to that side of the parent (every ancestor condition applies).'
    tools = {}
    for name, (desc, schema) in TOOLS.items():
        if name in ('save_profile', 'profile_summary'):
            continue
        props = dict(schema.get('properties') or {})
        if 'parent_id' in props:
            props['parent_id'] = {**props['parent_id'], 'description': scope_desc}
        if name == 'observe':
            desc = desc.replace('; optionally also pooled within two groups of people split by a saved profile (by_profile)', '')
            props = {k: v for k, v in props.items() if k not in ('by_profile', 'by_quantile')}
        if name in ('assess_card', 'create_node', 'revise_node'):
            props['card'] = card
        if name == 'assess_card':
            desc = ('MECHANISM. Read-only: fit each person\'s theta and cut by cross-fitting on their training days (in the condition) and '
                    'return the pooled cross-fitted evidence, quantiles chosen, parameters pooled, share of days without a value. Changes nothing.')
        elif name == 'create_node':
            desc = (f'MECHANISM. Register a card in the tree (root level, or as a child on one side of a node) after a semantic review. Maximum '
                    f'depth {MAX_DEPTH}, {MAX_NODES} nodes; at least {K_MIN_USERS} participants must have enough days ({MIN_GROUP_DAYS} per side).')
        elif name == 'revise_node':
            desc = 'MECHANISM. Replace a node\'s card (same condition); descendants are refitted.'
        elif name == 'view_tree':
            desc = 'The tree with pooled cross-fitted training evidence per node.'
        elif name == 'read_doc':
            desc = desc.replace(', measurement and profile guidance', ' and measurement guidance')
        tools[name] = (desc, {**schema, 'properties': props})
    return tools


class Server:
    def __init__(self, env, root, use_review, person_splits=True, docs=DOCS, role=None, allowance=QUERY_LIMIT):
        self.env, self.root, self.use_review, self.person_splits = env, root, use_review, person_splits
        self.docs = Path(docs)                       # the document set served by read_doc (docs/, or a frozen variant such as docs-v1/)
        self.role = role                             # multi-researcher studies: the researcher's name; None for the one-researcher study
        self.role_kind = 'condition' if env.scope else ('root' if role else None)
        self.allowance = allowance
        self.tools = _render_all(build_tools(person_splits, scoped=env.scope is not None))
        self.out_lock, self.log_lock = threading.Lock(), threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.budget_path = root / (f'query-budget-{role}.json' if role else 'query-budget.json')
        self.used = json.loads(self.budget_path.read_text(encoding='utf-8'))['used'] if self.budget_path.exists() else 0

    def charge(self, name, delta=1):
        """One unit per call that returns new pooled statistics; refused when the researcher's allowance is spent."""
        if name not in COUNTED:
            return
        with self.log_lock:
            if delta > 0 and self.used >= self.allowance:
                raise ValueError(f'The allowance of {self.allowance} pooled results for your part of the study is spent. '
                                 'Register what you can with what you already know, or call finish.')
            self.used = max(0, self.used + delta)
            self.budget_path.write_text(json.dumps({'used': self.used, 'limit': self.allowance}), encoding='utf-8')

    def send(self, message):
        data = (json.dumps(message, ensure_ascii=False) + '\n').encode('utf-8')
        with self.out_lock:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()

    def log(self, row):
        with self.log_lock, (self.root / 'tool-calls.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')

    def call(self, name, args):
        env = self.env
        if name not in self.tools:
            raise ValueError(f'Unknown tool {name}')
        env.reload()                                  # other researchers may have written the shared store
        scope = (args.pop('parent_id', None), args.pop('side', None))
        if name == 'read_doc':
            if args.get('name') not in ('task', 'research-data', 'research-statistics'):
                raise ValueError('name must be task, research-data or research-statistics')
            text = render_doc((self.docs / (args['name'] + '.md')).read_text(encoding='utf-8'), self.person_splits, self.role_kind)
            if args['name'] == 'task' and env.scope:
                text += '\n# Your situation\n\n```json\n' + json.dumps(env.describe_scope(), ensure_ascii=False, indent=1) + '\n```\n'
            return {'name': args['name'], 'text': text}
        if name == 'data_schema':
            return env.schema()
        if name == 'observe':
            return env.observe(args, *scope)
        if name == 'screen':
            ids = args.get('measurement_ids') or []
            if not 1 <= len(ids) <= 20:
                raise ValueError('Give 1 to 20 measurement_ids')
            return env.screen(ids)
        if name == 'measurement_summary':
            return env.measurement_summary(args.get('measurement_id'))
        if name == 'profile_summary':
            return env.profile_summary(args.get('profile_id'), *scope)
        if name == 'save_measurement':
            record = env.save_measurement(args)
            return {'measurement_id': record['id'], **env.measurement_summary(record['id'])}
        if name == 'save_profile':
            record = env.save_profile(args)
            return {'profile_id': record['id'], **env.profile_summary(record['id'])}
        if name == 'assess_card':
            result, _ = env.assess(args.get('card'), *scope)
            return result
        if name == 'create_node':
            scope = env.resolve_scope(*scope)
            assessed, personal = env.assess(args.get('card'), *scope)
            env._enough(assessed, personal)
            if self.use_review:
                from review import review
                card = assessed['card']
                if card['unit'] == 'person':
                    record, evidence = env.profiles[card['profile_id']], {k: assessed[k] for k in ('sides', 'profile_distribution', 'cut_over_people')}
                else:
                    record, evidence = env.records()[card['measurement_id']], assessed['training_evidence']
                condition = None
                if scope[0] is not None:
                    parent = env.node(scope[0])['card']
                    condition = {'parent_title': parent['title'], 'parent_unit': parent.get('unit', 'day'), 'side': scope[1],
                                 'meaning': 'the harness restricts this card to the ' + ('people' if parent.get('unit') == 'person' else 'days')
                                            + f' on the "{scope[1]}" side of the parent\'s cut, and to every ancestor condition'}
                verdict = review(card, record, evidence, self.root / 'reviews.jsonl', condition)
                if verdict['decision'] != 'pass':
                    return {'accepted': False, 'review': verdict, 'meaning': 'Not registered. Revise the card, the measurement or the profile and try again.'}
            created = env.create_node(assessed['card'], *scope, assessment=(assessed, personal))
            return {'accepted': True, **created}
        if name == 'revise_node':
            return env.revise_node(args.get('node_id'), args.get('card'))
        if name == 'delete_node':
            return env.delete_node(args.get('node_id'))
        if name == 'view_tree':
            return env.view_tree()
        if name == 'finish':
            payload = json.dumps({'time': datetime.now(timezone.utc).isoformat(), 'role': self.role, 'note': args.get('note', '')}, ensure_ascii=False)
            (self.root / (f'finished-{self.role}.json' if self.role else 'finished.json')).write_text(payload, encoding='utf-8')
            if env.scope:
                return {'finished': True, 'meaning': 'Your part is frozen. Stop working now: reply without further tool calls.'}
            return {'finished': True, 'meaning': 'The tree is frozen. Stop working now: reply without further tool calls.'}
        raise ValueError(f'Unknown tool {name}')

    def handle_call(self, request):
        params = request.get('params') or {}
        name, args = params.get('name'), dict(params.get('arguments') or {})
        for key in NESTED & set(args):
            if isinstance(args[key], str) and args[key].strip()[:1] in ('[', '{'):
                try:
                    args[key] = json.loads(args[key])
                except ValueError:
                    pass
        started = time.time()
        try:
            self.charge(name)
            try:
                result = self.call(name, args)
            except Exception:
                self.charge(name, -1)             # nothing came back: the unit is given back
                raise
            if isinstance(result, dict):
                result['pooled_results_remaining'] = self.allowance - self.used
            text, error = json.dumps(result, ensure_ascii=False, default=str), False
        except Exception as exc:
            text = json.dumps({'exception': type(exc).__name__, 'message': str(exc)[:1500],
                               'expected': 'Correct the argument or code using this feedback; nothing was changed.',
                               'pooled_results_remaining': self.allowance - self.used}, ensure_ascii=False)
            error = True
            if not isinstance(exc, (ValueError, KeyError, TypeError)):
                self.log({'time': datetime.now(timezone.utc).isoformat(), 'traceback': traceback.format_exc()})
        self.log({'time': datetime.now(timezone.utc).isoformat(), 'tool': name, 'error': error,
                  'seconds': round(time.time() - started, 3), 'result_chars': len(text)})
        self.send({'jsonrpc': '2.0', 'id': request['id'], 'result': {'content': [{'type': 'text', 'text': text}], 'isError': error}})

    def handle(self, request):
        method, rid = request.get('method'), request.get('id')
        if method == 'initialize':
            version = (request.get('params') or {}).get('protocolVersion', '2025-06-18')
            self.send({'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': version, 'capabilities': {'tools': {'listChanged': False}},
                       'serverInfo': {'name': 'psy', 'version': '3.1-cohort'}}})
        elif method == 'tools/list':
            self.send({'jsonrpc': '2.0', 'id': rid, 'result': {'tools': [{'name': n, 'description': d, 'inputSchema': s} for n, (d, s) in self.tools.items()]}})
        elif method == 'tools/call':
            self.pool.submit(self.handle_call, request)
        elif method == 'ping':
            self.send({'jsonrpc': '2.0', 'id': rid, 'result': {}})
        elif rid is not None:
            self.send({'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': f'Method not found: {method}'}})

    def serve(self):
        for line in sys.stdin.buffer:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line.decode('utf-8'))
            except ValueError:
                continue
            self.handle(request)
        self.pool.shutdown(wait=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--no-review', action='store_true')
    p.add_argument('--no-person-splits', action='store_true', help='day nodes only: no profiles, no person cards, no by_profile')
    p.add_argument('--docs', type=Path, default=DOCS, help='document directory served by read_doc (default harness/docs)')
    p.add_argument('--role', default=None, help='multi-researcher studies: this researcher\'s name')
    p.add_argument('--parent', default=None, help='condition researcher: the node whose side is studied')
    p.add_argument('--side', default=None, choices=['low', 'high'])
    p.add_argument('--allowance', type=int, default=QUERY_LIMIT, help='pooled results this researcher may receive')
    p.add_argument('--workers', type=int, default=None, help='sandbox processes at a time (default from PSY_WORKERS or 12)')
    a = p.parse_args()
    os.environ['PYTHONPATH'] = str(HERE) + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
    if a.workers:
        import cohort_env
        cohort_env.WORKERS = a.workers
    if (a.parent is None) != (a.side is None):
        p.error('--parent and --side go together')
    env = Cohort(a.env, a.data, person_splits=not a.no_person_splits, role=a.role, scope=(a.parent, a.side) if a.parent else None)
    Server(env, a.env, not a.no_review, not a.no_person_splits, a.docs, a.role, a.allowance).serve()


if __name__ == '__main__':
    main()
