"""Saved, replayable analysis programs over caller-authorized data.

Programs receive complete selected inputs outside LLM context. Results are
content-addressed JSON artifacts with explicit retrieval, never feature rules.
The controller, not model-authored code, supplies and authorizes all cases.
"""
from concurrent.futures import ThreadPoolExecutor
import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import tempfile

from .atomic_files import replace_file
from .features import clean_observation
from .worker import validate_code, validate_analysis_value

VERSION = "saved-analysis-python-tests-v2"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as stream:
        stream.write(encode(value))
        temporary = Path(stream.name)
    replace_file(temporary, path)


def valid_id(value, prefix):
    return isinstance(value, str) and re.fullmatch(prefix + r"_[0-9a-f]{24}", value) is not None


class AnalysisStore:
    def __init__(self, features, workspace=None):
        self.features = features
        self.root = Path(features.root) / "analyses"
        self.workspace = Path(workspace) if workspace else self.root / "workspace"

    def source_path(self, relative):
        if (not isinstance(relative, str) or not re.fullmatch(r"[A-Za-z0-9_/-]+\.py", relative)
                or relative.startswith("/") or any(part in ("", ".", "..") for part in relative.split("/"))):
            raise ValueError("use a relative .py path inside the coder workspace, e.g. analyses/sign_counts.py")
        root = self.workspace.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("program path escapes the coder workspace")
        return path

    def editor(self, args):
        command, relative = args.get("command"), args.get("path")
        if command == "view" and relative == ".":
            root = self.workspace
            return {"files": sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*.py"))}
        path = self.source_path(relative)
        if command == "create":
            if path.exists():
                if path.read_text(encoding="utf-8") == args.get("file_text"):
                    return {"path": relative, "saved": True, "reused": True, "source_hash": digest(args["file_text"])}
                raise ValueError("file already exists; view it or use str_replace")
            content = args.get("file_text")
        else:
            if not path.is_file():
                raise ValueError("program file not found; view '.' to list saved files")
            content = path.read_text(encoding="utf-8")
            if command == "view":
                lines = content.splitlines()
                window = args.get("view_range", [1, -1])
                if not isinstance(window, list) or len(window) != 2 or any(type(n) is not int for n in window):
                    raise ValueError("view_range must be [first_line, last_line], 1-based; -1 means end")
                start, end = window
                if start < 1 or (end != -1 and end < start):
                    raise ValueError("invalid line range")
                stop = min(len(lines), start + 119, len(lines) if end == -1 else end)
                return {"path": relative, "source_hash": digest(content), "total_lines": len(lines),
                        "first_line": start, "content": "\n".join(lines[start-1:stop]),
                        "next_line": stop + 1 if stop < len(lines) else None}
            if command != "str_replace":
                raise ValueError("command must be view, create or str_replace")
            old, new = args.get("old_str"), args.get("new_str")
            if not isinstance(old, str) or not old or not isinstance(new, str):
                raise ValueError("str_replace requires nonempty old_str and string new_str")
            if content.count(old) != 1:
                raise ValueError("old_str must match exactly once; view the current source and include enough context")
            content = content.replace(old, new, 1)
        if not isinstance(content, str) or not content.strip() or len(content) > 20000:
            raise ValueError("program source must contain 1..20000 characters")
        # Save drafts even with syntax errors: the execution result drives repair.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
            stream.write(content)
            temporary = Path(stream.name)
        replace_file(temporary, path)
        return {"path": relative, "source_hash": digest(content), "saved": True,
                "meaning": "Python source saved, not yet executed or validated. Run using run_analysis(path=...)."}

    def save(self, spec):
        if not isinstance(spec, dict) or set(spec) - {"name", "description", "code", "checks"}:
            raise ValueError("analysis spec accepts name, description, code and optional checks")
        for key in ("name", "description", "code"):
            if not isinstance(spec.get(key), str) or not spec[key].strip():
                raise ValueError("analysis spec requires name, description and analyze(data) code")
        try:
            validate_code(spec["code"], "analyze")
        except SyntaxError as error:
            raise ValueError(f"Python syntax error on line {error.lineno}: {error.msg}") from None
        checks = spec.get("checks", [])
        if not isinstance(checks, list) or len(checks) > 4:
            raise ValueError("analysis checks must be a list of at most four synthetic examples")
        normalized = {**spec, "checks": checks}
        program_id = "a_" + digest(normalized)[:24]
        path = self.root / "programs" / (program_id + ".json")
        if path.exists():
            return self.program(program_id)
        for check in checks:
            if not isinstance(check, dict) or set(check) != {"data", "expected"}:
                raise ValueError("analysis check needs data and expected")
            validate_analysis_value(check["expected"])
            actual = self.features._execute(spec["code"], check["data"], mode="analysis")["value"]
            from .numeric_checks import same_result
            if not same_result(actual, check["expected"]):
                raise ValueError("analysis known-answer check failed; inspect definition and synthetic example")
        record = {"program_id": program_id, "spec": normalized, "version": VERSION}
        write(path, record)
        return record

    def program(self, program_id):
        if not valid_id(program_id, "a"):
            raise ValueError("invalid analysis program ID")
        record = json.loads((self.root / "programs" / (program_id + ".json")).read_text(encoding="utf-8"))
        if record.get("program_id") != program_id or "a_" + digest(record["spec"])[:24] != program_id:
            raise ValueError("saved analysis program changed")
        return record

    def catalog(self, query="", offset=0):
        records = []
        for path in sorted((self.root / "programs").glob("a_*.json")):
            record = self.program(path.stem)
            if not query or query.lower() in encode(record).lower():
                records.append(record)
        page = records[offset:offset + 8]
        # Code is fetched only by an exact ID, otherwise show a short index.
        return {"programs": [{"program_id": r["program_id"], **{k: v for k, v in r["spec"].items()
                  if k in ("name", "description") or query == r["program_id"]}} for r in page],
                "total": len(records), "next_offset": offset + len(page) if offset + len(page) < len(records) else None}

    def execute(self, args, cases, scope, context):
        if sum(bool(args.get(k)) for k in ("spec", "program_id", "path")) != 1:
            raise ValueError("provide exactly one program path, analysis spec or saved program_id")
        if args.get("path"):
            source = self.source_path(args["path"]).read_text(encoding="utf-8")
            try:
                description = ast.get_docstring(ast.parse(source)) or Path(args["path"]).stem
            except SyntaxError as error:
                raise ValueError(f"Python syntax error on line {error.lineno}: {error.msg}") from None
            args = {**args, "spec": {"name": Path(args["path"]).stem, "description": description, "code": source}}
        bindings = args.get("bindings", {})
        if (not isinstance(bindings, dict) or len(bindings) > 8 or
                any(not isinstance(k, str) or not k.isidentifier() or k.startswith("_") for k in bindings)):
            raise ValueError("bindings map at most eight public names to saved feature IDs")
        known = {r["id"]: r for r in self.features.list()}
        if any(not isinstance(fid, str) or fid not in known for fid in bindings.values()):
            raise ValueError("analysis bindings must reference saved features")
        if not cases or len({c["id"] for c in cases}) != len(cases):
            raise ValueError("analysis requires nonempty unique authorized cases")
        cases = sorted(cases, key=lambda c: (str(c.get("date", "")), c["id"]))
        include_observation = args.get("include_observation", False)
        include_labels = args.get("include_labels", False)
        if not isinstance(include_observation, bool) or not isinstance(include_labels, bool):
            raise ValueError("include_observation/include_labels must be boolean")
        def row(case):
            values = self.features.compute(list(bindings.values()), case["observation"]) if bindings else {}
            result = {"case_id": case["id"], "date": case.get("date"),
                      "features": {name: values[fid] for name, fid in bindings.items()}}
            if include_observation:
                result["observation"] = clean_observation(case["observation"])
            if include_labels:
                result["label"] = case.get("label")
            return result
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(row, cases))
        data = {"rows": rows, "params": args.get("params", {}),
                "definitions": {name: {k: known[fid][k] for k in ("id", "name", "description", "unit", "contract")
                                       if k in known[fid]} for name, fid in bindings.items()}}
        # Authorize and compute inputs before persisting caller-authored code.
        program = self.save(args["spec"]) if args.get("spec") else self.program(args["program_id"])
        identity = {"version": VERSION, "program_id": program["program_id"], "input_hash": digest(data),
                    "scope": scope, "context": context}
        result_id = "ar_" + digest(identity)[:24]
        path = self.root / "results" / (result_id + ".json")
        cached = path.exists()
        if not cached:
            execution = self.features._execute(program["spec"]["code"], data, mode="analysis")
            value = execution["value"]
            record = {"result_id": result_id, "identity": identity, "program_id": program["program_id"],
                      "case_ids": [c["id"] for c in cases], "scope": scope,
                      "include_labels": include_labels, "bindings": bindings,
                      "source_hash": digest([{ "id": c["id"], "observation": clean_observation(c["observation"]),
                                              "label": c.get("label") if include_labels else None} for c in cases]),
                      "result": value, "result_hash": digest(value),
                      "self_test_status": execution.get("self_test_status", "not_provided"),
                      "measurement_error_cases": sum(any(v.get("quality", {}).get("status") == "error"
                                                          for v in r["features"].values()) for r in rows)}
            write(path, record)
        result = self.read(result_id, cases, context=context)
        return {**result, "cache_hit": cached}

    def read(self, result_id, cases, *, context, path=None, offset=0, limit=40):
        if not valid_id(result_id, "ar"):
            raise ValueError("invalid analysis result ID")
        record = json.loads((self.root / "results" / (result_id + ".json")).read_text(encoding="utf-8"))
        allowed = {c["id"]: c for c in cases}
        if (record.get("result_id") != result_id or "ar_" + digest(record["identity"])[:24] != result_id
                or record["identity"]["context"] != context
                or any(cid not in allowed for cid in record["case_ids"])):
            raise ValueError("analysis result is outside this authorized data context")
        selected = [allowed[cid] for cid in record["case_ids"]]
        source = [{"id": c["id"], "observation": clean_observation(c["observation"]),
                   "label": c.get("label") if record["include_labels"] else None} for c in selected]
        if digest(source) != record["source_hash"] or digest(record["result"]) != record["result_hash"]:
            raise ValueError("analysis result or source changed; execute again on current data")
        value = record["result"]
        keys = path or []
        if not isinstance(keys, list) or len(keys) > 12:
            raise ValueError("path must be a list of result object keys/list indices")
        for key in keys:
            value = value[key]
        offset, limit = max(0, int(offset)), max(1, min(256, int(limit)))
        base = {"result_id": result_id, "program_id": record["program_id"], "scope": record["scope"],
                "self_test_status": record.get("self_test_status", "not_provided"),
                "computed_case_count": len(record["case_ids"]), "include_labels": record["include_labels"],
                "measurement_error_cases": record["measurement_error_cases"],
                "meaning": "Executed exploratory analysis, not an admitted feature or independent validation.",
                "path": keys}
        if len(encode(value).encode()) <= 12000 and not isinstance(value, list):
            return {**base, "result": copy.deepcopy(value), "complete": True}
        if isinstance(value, (list, dict)):
            items = list(value.items()) if isinstance(value, dict) else value
            page = []
            for item in items[offset:offset + limit]:
                if len(encode([*page, item]).encode()) > 12000:
                    break
                page.append(item)
            if not page and offset < len(items):
                return {**base, "complete": False, "total_items": len(items),
                        "child_paths": [keys + [items[offset][0] if isinstance(value, dict) else offset]],
                        "instruction": "Read the child path; this item is too large to inline."}
            next_offset = offset + len(page)
            return {**base, "result": dict(page) if isinstance(value, dict) else page,
                    "total_items": len(items), "offset": offset,
                    "next_offset": next_offset if next_offset < len(items) else None,
                    "complete": offset == 0 and next_offset == len(items)}
        # Large strings are retrievable without silently truncating text.
        page = value[offset:offset + min(limit, 4096)]
        return {**base, "result": page, "total_items": len(value), "offset": offset,
                "next_offset": offset + len(page) if offset + len(page) < len(value) else None,
                "complete": offset == 0 and len(page) == len(value)}
