"""Frozen measurement semantics shared by search, review and blind matching."""
from copy import deepcopy
import hashlib

from .response_text import check_prose_text


DEFINITION_KEYS = ("description", "unit", "contract", "input_scope", "measurement_diagnostics")
CELL_KEYS = ("value", "quality", "evidence_id")
VERSION = "measurement-object-v1"


def normalize_contract(raw):
    if not isinstance(raw, dict):
        raise ValueError("contract must define window, reference, missing, kind and fields")
    result = {}
    for key in ("window", "reference", "missing"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip() or not check_prose_text(value):
            raise ValueError(f"contract.{key} must explain the measurement briefly; use 'none' when appropriate")
        result[key] = value.strip()
    kind, fields = raw.get("kind"), raw.get("fields")
    if kind not in ("scalar", "object") or not isinstance(fields, dict) or not 1 <= len(fields) <= 32:
        raise ValueError("contract kind must be scalar/object with 1..32 named fields")
    if kind == "scalar" and set(fields) != {"value"}:
        raise ValueError("scalar contract uses exactly one field named value")
    result.update(kind=kind, fields={})
    for key in sorted(fields):
        if not isinstance(key, str) or not key.strip() or len(key) > 80:
            raise ValueError("contract field names must be nonempty strings of at most 80 characters")
        field = fields[key]
        if not isinstance(field, dict):
            raise ValueError("each contract field needs meaning and unit")
        result["fields"][key] = {}
        for item in ("meaning", "unit"):
            value = field.get(item)
            if not isinstance(value, str) or not value.strip() or not check_prose_text(value):
                raise ValueError(f"contract field {key} needs {item}")
            result["fields"][key][item] = value.strip()
    return result


def normalize_result(value, contract):
    """Missing components become explicit nulls, never zero or invented values."""
    if contract["kind"] == "scalar":
        if isinstance(value, dict):
            raise ValueError("feature returned an object for a frozen scalar contract")
        return value
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - set(contract["fields"]):
        raise ValueError("feature output differs from frozen object fields; publish a new version to change fields")
    return {key: value.get(key) for key in contract["fields"]}


def definition(record):
    return {key: deepcopy(record[key]) for key in DEFINITION_KEYS if key in record}


def bound_definitions(store, hypotheses):
    """Retrieve the exact immutable versions used by cards, without observations.

    The real store verifies its content hashes. Never resolve by feature name or
    substitute the newest version. Legacy definitions are marked, not invented.
    """
    reader = getattr(store, "_read_record", None)
    legacy = {r["id"]: r for r in store.list()} if not callable(reader) else None
    pending = list(dict.fromkeys(fid for h in hypotheses for fid in h.get("feature_ids", [])))
    result = {}
    while pending:
        fid = pending.pop(0)
        if fid in result:
            continue
        record = reader(fid) if callable(reader) else legacy[fid]
        result[fid] = {"id": fid, "name": record.get("name"), **definition(record),
                       "dependencies": deepcopy(record.get("dependencies", {})),
                       "code_hash": record.get("code_hash") or hashlib.sha256(record["code"].encode()).hexdigest(),
                       "semantic_status": "frozen_contract" if "contract" in record else "legacy_description_only"}
        pending.extend(record.get("dependencies", {}).values())
    return result


INSTRUCTION = """
共同测量对象：feature_id指向不可变计算方法与contract，evidence_id指向该版本在同一观察输入上的结果。
contract明确window（观察窗口）、reference（比较背景/历史窗口；没有则none）、missing（缺失含义）、
kind（scalar或object）和fields（每个分量的meaning/unit；scalar只有value字段）。这些定义与逐日value/quality一起构成证据。
不同角色可以选择不同案例或查看代码生成的汇总，但不可用请求措辞重新解释同一版本。
先查catalog复用已有ID；确需改变测量含义、窗口或字段时另存版本并说明差异，不把改名当新观察。
所有用于画像判断的测量含义必须在description/contract中，不能只写在feature agent的note或私人上下文。
note用于建议、局限和下一步调查，不是另一份测量结果。未知背景不可补造，必要定义缺失应先补成新版本再交付。
"""
