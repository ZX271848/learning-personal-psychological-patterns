"""Frozen shallow trees: the same deterministic routing for learning and prediction."""
import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math

from .tree_data import CLASSES, ANCHOR
from datetime import date


def obj(properties, required=None):
    return {"type": "object", "properties": properties, "required": list(properties) if required is None else required,
            "additionalProperties": False}


TEXT = {"type": "string"}
STRINGS = {"type": "array", "items": TEXT}
NODE_SCHEMA = obj({"id": TEXT, "question": TEXT, "feature_id": TEXT,
    "cuts": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 2},
    "children": {**STRINGS, "minItems": 2, "maxItems": 3}})
CARD_SCHEMA = obj({"title": TEXT, "explanation": TEXT, "kind": {"enum": ["natural", "phenomenon"]},
    "root": TEXT, "nodes": {"type": "array", "items": NODE_SCHEMA, "minItems": 1, "maxItems": 3},
    "leaves": {"type": "array", "items": obj({"id": TEXT, "profile": TEXT}), "minItems": 2, "maxItems": 4},
    "replace_ids": STRINGS})


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_card(card, feature_ids, active_ids=()):
    if not isinstance(card, dict):
        raise ValueError('card must be a JSON object with nodes, leaves and mechanism fields, not a card ID or serialized string')
    if card.get("kind") not in ("natural", "phenomenon"):
        raise ValueError("kind must be natural or phenomenon")
    for name in ("title", "explanation"):
        if not isinstance(card.get(name), str) or not card[name].strip():
            raise ValueError(f"{name} must be a nonempty explanation")
    nodes, leaves = card.get("nodes", []), card.get("leaves", [])
    if not isinstance(nodes, list) or not isinstance(leaves, list) or any(not isinstance(n, dict) for n in nodes + leaves):
        raise ValueError('nodes and leaves must be arrays of JSON objects')
    if not 1 <= len(nodes) <= 3 or not 2 <= len(leaves) <= 4:
        raise ValueError("1..3 internal nodes and 2..4 leaves are permitted")
    ids = [n["id"] for n in nodes + leaves]
    if any(not isinstance(n, str) or not n for n in ids) or len(set(ids)) != len(ids):
        raise ValueError("All node/leaf IDs must be unique nonempty strings")
    internal = {n["id"]: n for n in nodes}
    terminal = {n["id"]: n for n in leaves}
    for node in nodes:
        cuts = node["cuts"]
        if node["feature_id"] not in feature_ids:
            raise ValueError("Every split requires a saved, frozen scalar feature ID")
        if (not isinstance(cuts, list) or len(cuts) not in (1, 2)
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in cuts)
                or sorted(set(cuts)) != cuts or len(node["children"]) != len(cuts) + 1):
            raise ValueError("Each split needs 1 or 2 increasing finite cuts and exactly cuts+1 children")
        if not node.get("question"):
            raise ValueError("Every split needs an interpretable question")
    if any(not leaf.get("profile") for leaf in leaves):
        raise ValueError("Every leaf needs a behavioral profile, not an invented class count")
    visited = set()
    def walk(nid, depth):
        if nid in visited:
            raise ValueError("Cycles and shared children are forbidden; this is a tree")
        visited.add(nid)
        if nid in terminal:
            return
        if nid not in internal or depth >= 2:
            raise ValueError("All children must exist and maximum decision depth is 2")
        for child in internal[nid]["children"]:
            walk(child, depth + 1)
    if card.get("root") not in internal:
        raise ValueError("Root must identify an internal node")
    walk(card["root"], 0)
    if visited != set(ids):
        raise ValueError("Unused nodes/leaves are forbidden")
    replacements = card.get("replace_ids")
    if not isinstance(replacements, list) or len(set(replacements)) != len(replacements) or not set(replacements) <= set(active_ids):
        raise ValueError("replace_ids must be unique currently active cards")
    return {**deepcopy(card), "id": "tree_" + fingerprint(card)[:20]}


def route(card, values):
    nodes = {n["id"]: n for n in card["nodes"]}
    node_id, path = card["root"], []
    while node_id in nodes:
        node = nodes[node_id]
        value = values.get(node["feature_id"])
        if type(value) not in (int, float) or not math.isfinite(value):
            return None, path
        child = sum(value > cut for cut in node["cuts"])
        path.append({"node": node_id, "branch": child})
        node_id = node["children"][child]
    return node_id, path


def distribution(labels, prior=None, strength=1.0):
    counts = Counter(labels)
    if prior is None:
        # Fixed Jeffreys smoothing keeps absent training classes defined.
        return [(counts[c] + 0.5) / (len(labels) + 2.5) for c in CLASSES]
    return [(counts[c] + strength * prior[i]) / (len(labels) + strength) for i, c in enumerate(CLASSES)]


def fit(cards, cases, values):
    prior = distribution([c["label"] for c in cases])
    models = []
    for card in cards:
        labels = {leaf["id"]: [] for leaf in card["leaves"]}
        for case in cases:
            leaf, _ = route(card, values[case["id"]])
            if leaf is not None:
                labels[leaf].append(case["label"])
        models.append({"card": card, "leaves": {leaf: {"counts": dict(Counter(scores)), "n": len(scores),
            "probabilities": distribution(scores, prior)} for leaf, scores in labels.items()}})
    return {"prior": prior, "models": models, "training_n": len(cases)}


def predict(model, values):
    votes = []
    routes = {}
    for m in model["models"]:
        leaf, _ = route(m["card"], values)
        routes[m["card"]["id"]] = leaf
        if leaf is not None and m["leaves"][leaf]["n"]:
            votes.append(m["leaves"][leaf]["probabilities"])
    probs = [sum(p[i] for p in votes) / len(votes) for i in range(5)] if votes else model["prior"]
    label = CLASSES[max(range(5), key=lambda i: (probs[i], model["prior"][i], -i))]
    return {"predicted": label, "probabilities": probs, "routes": routes, "prior_fallback": not votes}


def metrics(predictions):
    n = len(predictions)
    if not n:
        return {"n": 0, "accuracy": None, "macro_f1": None, "log_loss": None}
    confusion = [[0] * 5 for _ in CLASSES]
    losses, fallback = [], 0
    for row in predictions:
        i, j = CLASSES.index(row["actual"]), CLASSES.index(row["predicted"])
        confusion[i][j] += 1
        losses.append(-math.log(max(1e-15, row["probabilities"][i])))
        fallback += bool(row.get("prior_fallback"))
    f1, per_class = [], {}
    for i, c in enumerate(CLASSES):
        tp, total, predicted = confusion[i][i], sum(confusion[i]), sum(r[i] for r in confusion)
        score = 2 * tp / (total + predicted) if total + predicted else 0.0
        f1.append(score)
        per_class[c] = {"support": total, "predicted": predicted, "f1": score}
    return {"n": n, "accuracy": sum(confusion[i][i] for i in range(5)) / n,
        "macro_f1": sum(f1) / 5, "log_loss": sum(losses) / n, "confusion": confusion,
        "per_class": per_class, "prior_fallback_days": fallback}


def evaluate(model, cases, values):
    rows = [{"id": c["id"], "actual": c["label"], **predict(model, values[c["id"]])} for c in cases]
    return {"metrics": metrics(rows), "predictions": rows}


def crossfit(cards, cases, values):
    # Five deterministic calendar-block folds INSIDE exploration. The agent has
    # seen exploration labels: these are search feedback, not unbiased test scores.
    folds = {c["id"]: ((date.fromisoformat(c["date"]) - ANCHOR).days // 8) % 5 for c in cases}
    predictions = []
    for fold in range(5):
        learn = [c for c in cases if folds[c["id"]] != fold]
        check = [c for c in cases if folds[c["id"]] == fold]
        if not learn or not check:
            continue
        predictions.extend(evaluate(fit(cards, learn, values), check, values)["predictions"])
    return metrics(predictions)


def better(new, old):
    return new["accuracy"] > old["accuracy"] + 1e-10 or (
        abs(new["accuracy"] - old["accuracy"]) < 1e-10 and new["log_loss"] < old["log_loss"] - 1e-4)


def coverage_report(card, cases, values, records):
    leaves, branches, unknown = Counter(), {}, 0
    for case in cases:
        leaf, path = route(card, values[case["id"]])
        if leaf is None:
            unknown += 1
        else:
            leaves[leaf] += 1
        for step in path:
            branches.setdefault(step["node"], Counter())[step["branch"]] += 1
    code_reports = []
    for fid in sorted({n["feature_id"] for n in card["nodes"]}):
        record = records[fid]
        tree = ast.parse(record["code"])
        code_reports.append({"id": fid, "name": record["name"], "description": record["description"],
            "unit": record["unit"], "code": record["code"], "code_hash": record["code_hash"],
            "input_scope": record.get('input_scope'),
            "measurement_diagnostics": record.get('measurement_diagnostics', {'status': 'legacy_unchecked', 'meaning': 'No automatic input-window isolation checks; replayed is not semantic approval.'}),
            "comparisons": sum(isinstance(n, ast.Compare) for n in ast.walk(tree)),
            "boolean_operations": sum(isinstance(n, ast.BoolOp) for n in ast.walk(tree)),
            "conditionals": sum(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(tree)),
            "field_literals": sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}),
            "complexity_note": "Counts include missing-data checks; reviewer must distinguish quality checks from hidden behavioral rule trees."})
    n = len(cases)
    min_root, min_leaf = max(6, math.ceil(.15 * n)), max(4, math.ceil(.05 * n))
    root_counts = [branches.get(card["root"], {}).get(i, 0) for i in range(len(next(nod for nod in card["nodes"] if nod["id"] == card["root"])["children"]))]
    failures = []
    if n - unknown < .6 * n:
        failures.append("fewer than 60% of training days reach a known leaf")
    if any(count < min_root for count in root_counts):
        failures.append(f"every root branch needs at least {min_root} training days (broad situation split)")
    if any(leaves[leaf["id"]] < min_leaf for leaf in card["leaves"]):
        failures.append(f"every leaf needs at least {min_leaf} training days")
    return {"n": n, "unknown": unknown, "computable_coverage": (n - unknown) / n if n else 0,
        "root_branch_counts": root_counts, "leaf_counts": dict(leaves), "node_branch_counts": branches,
        "hard_failures": failures, "feature_definitions": code_reports,
        "note": "Broad coverage is not proof of relevance/generalization. Composite features are permitted, hidden deep rule searches are not."}
