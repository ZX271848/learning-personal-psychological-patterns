"""Frozen, sibling-context ordinal contrasts; lower PMData score = more stress."""
from collections import Counter
from copy import deepcopy
import math

from .tree_cards import CARD_SCHEMA as TREE_SCHEMA, obj, TEXT, validate_card as validate_tree, route, fingerprint

CARD_SCHEMA = deepcopy(TREE_SCHEMA)
CARD_SCHEMA['properties']['comparisons'] = {'type': 'array', 'minItems': 1, 'maxItems': 3,
    'items': obj({'id': TEXT, 'higher': TEXT, 'lower': TEXT, 'rationale': TEXT})}
CARD_SCHEMA['required'].append('comparisons')


def validate_card(card, feature_ids, active_ids=()):
    clean = validate_tree(card, feature_ids, active_ids)
    comparisons = clean.get('comparisons')
    if not isinstance(comparisons, list) or not 1 <= len(comparisons) <= 3:
        raise ValueError('Declare 1..3 directional comparisons between sibling child subtrees')
    ids, pairs = set(), set()
    for comp in comparisons:
        if not isinstance(comp, dict):
            raise ValueError('Each comparison must be a JSON object with id, higher, lower and rationale')
        if any(not isinstance(comp.get(k), str) or not comp[k].strip() for k in ('id', 'higher', 'lower', 'rationale')):
            raise ValueError('Each comparison needs id, higher, lower and a rationale')
        pair = frozenset((comp['higher'], comp['lower']))
        if len(pair) != 2 or pair in pairs or comp['id'] in ids:
            raise ValueError('No self, repeated or reverse-duplicate comparisons')
        if not any(pair <= set(n['children']) for n in clean['nodes']):
            raise ValueError('Compared groups must be two children of the SAME node; a child can be an entire subtree')
        ids.add(comp['id']); pairs.add(pair)
    clean['id'] = 'contrast_' + fingerprint(card)[:20]
    return clean


def reached(card, values):
    _, path = route(card, values)
    nodes = {n['id']: n for n in card['nodes']}
    # Membership in an already reached parent branch does not require a later
    # descendant measurement. Later missingness cannot change that parent group.
    return {nodes[p['node']]['children'][p['branch']] for p in path}


def compare(higher, lower, total):
    a, b = Counter(higher), Counter(lower)
    wins = sum(na * nb for x, na in a.items() for y, nb in b.items() if x < y)
    ties = sum(na * b[x] for x, na in a.items())
    pairs = len(higher) * len(lower)
    score = (wins + .5 * ties) / pairs if pairs else None
    return {'n_higher': len(higher), 'n_lower': len(lower), 'n_total': total,
            'coverage': (len(higher) + len(lower)) / total if total else 0,
            'pairs': pairs, 'wins': wins, 'ties': ties, 'losses': pairs - wins - ties,
            'score': score, 'baseline': .5, 'excess': score - .5 if score is not None else None,
            'higher_counts': dict(a), 'lower_counts': dict(b),
            'status': 'unevaluable' if not pairs else 'sparse' if min(len(higher), len(lower)) < 4 else 'observed',
            'sample_note': 'Pairs reuse days and are not independent sample size; no iid significance claim.'}


def evaluate(card, cases, values):
    groups = {c['id']: reached(card, values[c['id']]) for c in cases}
    rows = []
    for comp in card['comparisons']:
        a = [c['label'] for c in cases if comp['higher'] in groups[c['id']]]
        b = [c['label'] for c in cases if comp['lower'] in groups[c['id']]]
        rows.append({**comp, **compare(a, b, len(cases))})
    valid = [r['score'] for r in rows if r['score'] is not None]
    return {'comparisons': rows, 'n': len(cases), 'baseline': .5,
            'mean_score': sum(valid) / len(valid) if valid else None,
            'mean_excess': sum(s - .5 for s in valid) / len(valid) if valid else None,
            'evaluable': len(valid), 'declared': len(rows),
            'aggregation_note': 'Descriptive equal-comparison mean only; inspect each comparison, no ensemble classification.'}


def training_gate(evidence):
    minimum = max(4, math.ceil(.05 * evidence['n']))
    problems = []
    for r in evidence['comparisons']:
        if min(r['n_higher'], r['n_lower']) < minimum:
            problems.append(f"{r['id']}: each group needs >= {minimum} exploration days")
        if r['score'] is None or r['score'] <= .5:
            problems.append(f"{r['id']}: declared direction has no positive exploration advantage over 50%")
    return {'pass': not problems, 'reasons': problems,
            'meaning': 'Provisional exploration support, not significance or demonstrated generalization.'}


def replacement_gate(new, parents):
    if new['evaluable'] != new['declared'] or any(p['evaluable'] != p['declared'] for p in parents):
        return False, 'Validation comparison missing a group; cannot establish non-degradation, retain parents.'
    if any(new['mean_excess'] < p['mean_excess'] - 1e-12 for p in parents):
        return False, 'New card validation mean direction advantage is lower than a parent; retain parents.'
    return True, 'Validation direction protection passed; coverage and meaning still require PI reflection.'


def comparison_signatures(card):
    """Exact directed group meanings over frozen features, not observed row overlap.

    Paths are intersections of (lower, upper] intervals. Reordering node IDs or
    extending a child subtree does not change an ancestor's group. Different
    feature definitions are conservatively not treated as equivalent.
    """
    nodes = {n['id']: n for n in card['nodes']}
    paths = {}

    def walk(nid, constraints):
        paths[nid] = tuple(sorted((fid, lo, hi) for fid, (lo, hi) in constraints.items()))
        if nid not in nodes:
            return
        node = nodes[nid]
        for index, child in enumerate(node['children']):
            following = dict(constraints)
            lo, hi = following.get(node['feature_id'], (None, None))
            if index:
                lower = node['cuts'][index - 1]
                lo = lower if lo is None else max(lo, lower)
            if index < len(node['cuts']):
                upper = node['cuts'][index]
                hi = upper if hi is None else min(hi, upper)
            following[node['feature_id']] = (lo, hi)
            walk(child, following)

    walk(card['root'], {})
    return {c['id']: (paths[c['higher']], paths[c['lower']]) for c in card['comparisons']}


def withdrawal_plan(candidate, parents):
    """Admission may add conditional knowledge without erasing broader claims."""
    new = comparison_signatures(candidate)
    matches, withdrawable, retained = {}, [], []
    for parent in parents:
        matched = {cid: next((nid for nid, signature in new.items() if signature == old), None)
                   for cid, old in comparison_signatures(parent).items()}
        matches[parent['id']] = matched
        (withdrawable if all(matched.values()) else retained).append(parent['id'])
    return {'withdrawable': withdrawable, 'retained': retained, 'comparison_matches': matches,
            'meaning': 'Withdraw only parents whose every directed comparison is carried forward with identical frozen-feature groups. Narrowed, changed or unproven-equivalent scopes retain the old card; this does not reject the new hypothesis. A higher local score is not evidence against omitted contexts.'}


def preserved_comparison_gate(new, old, matches):
    """Compare the SAME claim, never compensate for its loss with another mean."""
    new_rows = {c['id']: c for c in new['comparisons']}
    for row in old['comparisons']:
        replacement = new_rows.get(matches.get(row['id']))
        if replacement is None or row['score'] is None or replacement['score'] is None:
            return False, 'Preserved comparison lacks evaluable validation evidence; retain parent.'
        if replacement['score'] < row['score'] - 1e-12:
            return False, 'The same preserved comparison lost validation direction advantage; retain parent.'
    return True, 'All old directed comparisons are preserved without validation degradation.'


def explain(card, cases, values, records):
    from .contrast_review import actual_groups
    return {'card_id': card['id'], 'scope': 'training_only', 'explanation': card['explanation'],
            'actual_groups': actual_groups(card),
            'nodes': card['nodes'], 'leaves': card['leaves'], 'evidence': evaluate(card, cases, values),
            'feature_definitions': {fid: {k: records[fid][k] for k in ('name', 'description', 'unit', 'code_hash') if k in records[fid]}
                                    for fid in {n['feature_id'] for n in card['nodes']}},
            'meaning': 'Frozen context comparison, original lower score means more stress. No absolute class prediction, causal proof or automatic direction flip.'}
