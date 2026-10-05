"""Executable input boundaries and finite diagnostics, not semantic approval."""
from copy import deepcopy
from datetime import date, timedelta

from .data import clean_observation, OBSERVATION_KEYS
from .numeric_checks import same_result


def normalize_scope(raw):
    if not isinstance(raw, dict) or set(raw) != {'current_paths', 'history_paths', 'history_days'}:
        raise ValueError('input_scope requires current_paths, history_paths, history_days')
    result = {}
    for key in ('current_paths', 'history_paths'):
        paths = raw[key]
        if not isinstance(paths, list) or len(paths) > 32:
            raise ValueError(f'input_scope.{key} must be a list of at most 32 dotted paths')
        for path in paths:
            if (not isinstance(path, str) or not path or
                    any(not part.isidentifier() or part.startswith('_') for part in path.split('.')) or
                    path.split('.')[0] not in set(OBSERVATION_KEYS) - {'history'}):
                raise ValueError('Use exact observation paths, e.g. wearable.sleep_events; history is declared separately. Select list containers, not [] or flattened keys.')
        result[key] = sorted(set(paths))
    days = raw['history_days']
    if type(days) is not int or not 0 <= days <= 7 or bool(days) != bool(result['history_paths']):
        raise ValueError('history_days is 0 with no history_paths, otherwise 1..7 previous calendar days')
    result['history_days'] = days
    return result


def at_path(obj, path):
    for part in path.split('.'):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def select_paths(obj, paths):
    result = {}
    for path in paths:
        parts = path.split('.')
        source, target = obj, result
        for part in parts[:-1]:
            if not isinstance(source, dict) or part not in source:
                break
            source = source[part]
            target = target.setdefault(part, {})
        else:
            if isinstance(source, dict) and parts[-1] in source:
                target[parts[-1]] = deepcopy(source[parts[-1]])
    return result


def bounded_history(observation, days):
    try:
        today = date.fromisoformat(observation['date'])
        return [old for old in observation.get('history', [])
                if 1 <= (today - date.fromisoformat(old['date'])).days <= days]
    except (KeyError, TypeError, ValueError):
        raise ValueError('A history measurement needs ISO date on current and historical observations; cannot infer a calendar window from list position') from None


def scoped_observation(observation, scope):
    """The same input boundary is applied at save, analysis and evaluation."""
    result = select_paths(observation, scope['current_paths'])
    result['history'] = ([select_paths(old, scope['history_paths'])
                          for old in bounded_history(observation, scope['history_days'])]
                         if scope['history_days'] else [])
    if 'inputs' in observation:
        result['inputs'] = deepcopy(observation['inputs'])
    return result


def dropped_paths(raw, clean, prefix=''):
    """Report removed caller-supplied fields; never echo their potentially private values."""
    result = []
    if isinstance(raw, dict):
        for key, value in raw.items():
            path = f'{prefix}.{key}' if prefix else str(key)
            if not isinstance(clean, dict) or key not in clean:
                result.append(path)
            else:
                result.extend(dropped_paths(value, clean[key], path))
    elif isinstance(raw, list) and isinstance(clean, list):
        for i, item in enumerate(raw):
            if i < len(clean):
                result.extend(dropped_paths(item, clean[i], f'{prefix}[{i}]'))
    return result


def _alter(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value * 2 + 101
    if isinstance(value, list):
        return [_alter(v) for v in value]
    if isinstance(value, dict):
        return {k: _alter(v) for k, v in value.items()}
    return value


def scope_diagnostics(store, spec, examples):
    """Challenge unrelated inputs, including historical copies of current sensors.

    This deliberately tests full-input code against its declared projection before
    enforcing that projection in production. An altered answer is an error, not a
    silently repaired feature. Passing finite checks does not prove the prose.
    """
    scope = spec['input_scope']
    probes = 0
    for index, example in enumerate(examples):
        base = clean_observation(example)
        if 'inputs' in example:
            base['inputs'] = example['inputs']
        base.setdefault('date', '2000-01-08')
        projected = scoped_observation(base, scope)
        kwargs = {'inputs': base['inputs']} if 'inputs' in base else {}
        expected = store._execute(spec['code'], projected, **kwargs)['value']
        variants = [('full_input', base)]
        # Add a conflicting previous day even when all authored checks omit history.
        old = _alter({k: v for k, v in base.items() if k not in ('history', 'inputs')})
        old['date'] = (date.fromisoformat(base['date']) - timedelta(days=1)).isoformat()
        if scope['history_days'] == 0:
            variants.append(('unrequested_history', dict(base, history=[old])))
        older = deepcopy(old)
        older['date'] = (date.fromisoformat(base['date']) - timedelta(days=scope['history_days'] + 1)).isoformat()
        variants.append(('outside_history_window', dict(base, history=base.get('history', []) + [older])))
        # Remove all unrequested current fields, and retain exactly the same history.
        variants.append(('declared_projection', projected))
        for kind, probe in variants:
            if scope['history_days']:
                # Calendar slicing belongs to the harness. A valid history mean
                # need not reimplement date arithmetic in the restricted worker.
                probe = dict(probe, history=bounded_history(probe, scope['history_days'])) if kind != 'declared_projection' else probe
            actual = store._execute(spec['code'], probe, **kwargs)['value']
            probes += 1
            if not same_result(expected, actual):
                raise ValueError(f'MeasurementScopeError: {kind}, example {index + 1}: output changes outside input_scope. Repair the input path/window, or disclose a changed measurement to the researcher; do not merely widen scope to make a test pass.')
    return {'status': 'passed', 'probes': probes, 'input_scope': scope,
            'meaning': 'Finite synthetic/available-input isolation checks; scoped inputs enforced during execution. Not independent semantic approval.',
            'authored_checks': len(spec.get('checks', [])),
            'history_checks': sum(bool(c['observation'].get('history')) for c in spec.get('checks', []))}
