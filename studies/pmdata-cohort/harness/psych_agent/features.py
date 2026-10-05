"""Versioned, replayable numeric feature methods invented by the learning agent."""
from __future__ import annotations
from .atomic_files import replace_file

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .data import clean_observation
from .worker import validate_code, validate_value
from .response_text import check_prose_text
from .feature_contract import normalize_contract, normalize_result, definition, VERSION
from .measurement_scope import normalize_scope, scoped_observation, scope_diagnostics, dropped_paths


class FeatureError(ValueError):
    pass


class KnownAnswerCheckError(FeatureError):
    """Useful check differences with the original stable repeat-error identity."""

    # FeatureAgent historically hashed tool + exception class + this message.
    # Reuse that exact seed so a changing diagnostic cannot reset old attempts.
    repeat_key = "FeatureErrorfeature failed a declared known-answer check"

    def __init__(self, index, expected, actual=None, *, worker_error=None):
        def short_value(value):
            text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
            return text if len(text) <= 200 else text[:197] + "..."

        difference = ("worker_error=" + _safe_check_worker_error(worker_error)
                      if worker_error is not None else "actual=" + short_value(actual))
        message = (f"feature failed a declared known-answer check [check_index={index}, 1-based]: "
                   f"expected={short_value(expected)}; {difference}. "
                   "Compare the measurement definition, code and hand-calculated example; "
                   "do not simply change expected to actual. The difference does not establish which is correct.")
        super().__init__(message[:700])


def _safe_check_worker_error(error):
    # Recipe-raised messages can interpolate an entire observation. Report a
    # bounded error category/hint, never copy that arbitrary message or code.
    kind = str(error).split(":", 1)[0]
    hints = {"ZeroDivisionError": "zero divisor; check zero/missing handling",
             "KeyError": "required key absent; check the declared input shape",
             "IndexError": "index outside sequence; check input lengths",
             "TypeError": "operation incompatible with supplied value types",
             "ValueError": "invalid value or explicit recipe rejection",
             "OverflowError": "numeric operation overflow",
             "NameError": "unavailable or undefined recipe name"}
    if kind in hints:
        return kind + ": " + hints[kind]
    if str(error) == "feature exceeded wall-time limit":
        return "wall-time limit exceeded"
    return "feature worker failed; no valid numeric result (message withheld)"


def _valid_id(value):
    return (isinstance(value, str) and len(value) == 22 and value.startswith("f_")
            and all(c in "0123456789abcdef" for c in value[2:]))


def _spec_id(spec):
    canonical = json.dumps(spec, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return "f_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def _synthetic_observation():
    baseline = {"date": "2000-01-01", "weekday": 5, "hours": [0.0] * 8 + [10.0] * 4 + [0.0] * 12,
                "apps": {"example.messages": 25.0, "example.browser": 15.0}, "total_minutes": 40.0,
                "app_hours": {"example.messages": [0.0] * 8 + [6.25] * 4 + [0.0] * 12,
                              "example.browser": [0.0] * 8 + [3.75] * 4 + [0.0] * 12},
                "observed_hours": [8, 9, 10, 11], "quality": {"synthetic": True}}
    current = dict(baseline, date="2000-01-08", total_minutes=60.0,
                   apps={"example.messages": 30.0, "example.browser": 30.0})
    current["hours"] = [0.0] * 8 + [10.0] * 4 + [0.0] * 8 + [10.0] * 2 + [0.0] * 2
    current["app_hours"] = {package: [h / 2 for h in current["hours"]] for package in current["apps"]}
    current["history"] = [dict(baseline, date=f"2000-01-{day:02d}") for day in range(1, 8)]
    return current


class FeatureStore:
    def __init__(self, root, timeout=6.0, max_parallel=4):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.timeout = max(0.2, min(float(timeout), 30.0))
        self._slots = threading.BoundedSemaphore(max(1, int(max_parallel)))
        self._lock = threading.RLock()
        self._cache = {}
        self._worker = Path(__file__).with_name("worker.py")

    def _read_record(self, feature_id):
        if not _valid_id(feature_id):
            raise FeatureError("invalid feature id")
        record = json.loads((self.root / f"{feature_id}.json").read_text(encoding="utf-8"))
        spec = {key: record[key] for key in ("name", "description", "code", "unit")}
        for optional in ("checks", "parent_feature_ids", "contract", "dependencies", "input_scope"):
            if optional in record:
                spec[optional] = record[optional]
        # Earlier records can omit the empty checks field, with either original
        # no-checks hash or a normalized empty-checks hash. Never rewrite old IDs.
        expected_ids = {_spec_id(spec)}
        if "checks" not in record and "parent_feature_ids" not in record:
            expected_ids.add(_spec_id(dict(spec, checks=[])))
        if feature_id not in expected_ids or record.get("id") != feature_id:
            raise FeatureError("stored feature changed after its version was frozen")
        version = 5 if "input_scope" in record else 4 if "dependencies" in record else 3 if "contract" in record else 2 if "parent_feature_ids" in record else 1
        if record.get("record_format_version", version) != version:
            raise FeatureError("stored feature format version does not match its hash scheme")
        if "contract" in record and normalize_contract(record["contract"]) != record["contract"]:
            raise FeatureError("stored measurement contract is not canonical")
        if "dependencies" in record:
            self._validate_dependencies(record["dependencies"])
        if 'input_scope' in record and normalize_scope(record['input_scope']) != record['input_scope']:
            raise FeatureError('stored input scope is not canonical')
        parents = record.get("parent_feature_ids", [])
        if (not isinstance(parents, list) or len(parents) > 4 or any(not _valid_id(p) for p in parents)
                or parents != sorted(set(parents))):
            raise FeatureError("stored feature has invalid parent references")
        code_hash = hashlib.sha256(record["code"].encode("utf-8")).hexdigest()
        if record.get("code_hash", code_hash) != code_hash:
            raise FeatureError("stored feature code hash changed after its version was frozen")
        # Normalize the view only. Legacy files stay byte-for-byte untouched.
        record.update(checks=record.get("checks", []), parent_feature_ids=parents,
                      code_hash=code_hash, record_format_version=version)
        return record

    def _execute(self, code, observation, *, mode="feature", inputs=None):
        safe = observation if mode == "analysis" else clean_observation(observation)
        if inputs is not None and mode == "feature":
            safe["inputs"] = self._clean_inputs(inputs)
        request = json.dumps({"code": code, "observation": safe, "mode": mode}, allow_nan=False).encode("utf-8")
        if len(request) > (16 if mode == "analysis" else 2) * 1024 * 1024:
            raise FeatureError("observation exceeds worker input limit")
        env = {key: value for key, value in os.environ.items()
               if key.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "LANG", "LC_ALL"}}
        with self._slots, tempfile.TemporaryDirectory(prefix="psych_feature_") as working_dir:
            try:
                process = subprocess.run([sys.executable, "-I", "-S", str(self._worker)], input=request,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=working_dir,
                                         env=env, timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired as exc:
                raise FeatureError("feature exceeded wall-time limit") from exc
        if len(process.stdout) > (2 * 1024 * 1024 if mode == "analysis" else 32768):
            raise FeatureError("worker output exceeds result limit")
        try:
            response = json.loads(process.stdout)
        except (ValueError, UnicodeDecodeError) as exc:
            raise FeatureError(f"worker exited without valid result (code {process.returncode}); resource limit possible") from exc
        if not response.get("ok"):
            raise FeatureError(response.get("error", "feature failed"))
        if process.returncode:
            raise FeatureError(f"worker failed after computation (code {process.returncode})")
        return response

    @staticmethod
    def _clean_inputs(inputs):
        if not isinstance(inputs, dict):
            raise FeatureError("dependency inputs must be a dictionary")
        result = {}
        for name, item in inputs.items():
            if not isinstance(item, dict):
                raise FeatureError(f"inputs.{name} must be an object containing value and optional quality")
            quality = item.get("quality", {})
            if not isinstance(quality, dict):
                raise FeatureError(f"inputs.{name}.quality must be an object such as {{'status': 'ok'}}; omit quality if unspecified, use value=null for a missing measurement")
            result[name] = {"value": validate_value(item.get("value")),
                            "quality": {"status": quality.get("status", "ok")}}
        return result

    @staticmethod
    def _validate_dependencies(dependencies):
        if (not isinstance(dependencies, dict) or not 1 <= len(dependencies) <= 8
                or any(not isinstance(k, str) or not k.isidentifier() or k.startswith("_")
                       or not _valid_id(v) for k, v in dependencies.items())):
            raise FeatureError("dependencies must map 1..8 public aliases to saved feature IDs")

    def _with_inputs(self, record, observation, stack=()):
        safe = clean_observation(observation)
        dependencies = record.get("dependencies")
        if dependencies:
            values = self.compute(list(dependencies.values()), observation, _stack=stack)
            if any(v.get("quality", {}).get("status") == "error" for v in values.values()):
                raise FeatureError("dependency calculation failed; do not treat it as missing")
            safe["inputs"] = {alias: values[fid] for alias, fid in dependencies.items()}
        return safe

    def _normalize_spec(self, spec):
        if not isinstance(spec, dict):
            raise FeatureError("spec must be a dictionary")
        normalized = {}
        for key, limit in (("name", 120), ("description", 20000), ("code", 20000), ("unit", 160)):
            value = spec.get(key)
            if key == "description":
                if not check_prose_text(value) or not value.strip():
                    raise FeatureError("description must be nonempty text within the local 3000-word tolerance")
            elif not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise FeatureError(f"{key} must be nonempty text of at most {limit} characters")
            normalized[key] = value.strip()
        try:
            validate_code(normalized["code"])
        except (ValueError, SyntaxError) as exc:
            raise FeatureError(str(exc)) from exc
        checks = spec.get("checks", [])
        if not isinstance(checks, list) or len(checks) > 4:
            raise FeatureError("checks must be a list of at most four {observation, expected} checks")
        normalized["checks"] = []
        for check in checks:
            if not isinstance(check, dict) or "observation" not in check or "expected" not in check:
                raise FeatureError("each check requires observation and expected")
            try:
                example = clean_observation(check["observation"])
                removed = dropped_paths(check['observation'], example)
                removed = [p for p in removed if not ("dependencies" in spec and p == 'inputs')]
                if removed:
                    raise FeatureError('Check input contains fields not delivered to compute: ' + ', '.join(removed[:12]) + '. Use nested canonical observation fields, not read_training display/flattened paths. No values were evaluated.')
                if "dependencies" in spec and "inputs" in check["observation"]:
                    example["inputs"] = self._clean_inputs(check["observation"]["inputs"])
                normalized["checks"].append({"observation": example,
                                             "expected": validate_value(check["expected"])})
            except ValueError as exc:
                raise FeatureError(str(exc)) from exc
        parents = spec.get("parent_feature_ids", [])
        if not isinstance(parents, list) or len(parents) > 4 or any(not _valid_id(p) for p in parents):
            raise FeatureError("parent_feature_ids must contain at most four valid feature IDs")
        normalized["parent_feature_ids"] = sorted(set(parents))
        if 'input_scope' in spec:
            normalized['input_scope'] = normalize_scope(spec['input_scope'])
        if "contract" in spec:
            normalized["contract"] = normalize_contract(spec["contract"])
        if "dependencies" in spec:
            self._validate_dependencies(spec["dependencies"])
            normalized["dependencies"] = dict(sorted(spec["dependencies"].items()))
            for dependency in normalized["dependencies"].values():
                self._read_record(dependency)
        for parent_id in normalized["parent_feature_ids"]:
            try:
                self._read_record(parent_id)
            except (OSError, ValueError, KeyError) as exc:
                raise FeatureError("parent feature must be an existing valid record in this store") from exc
        return normalized

    def _existing_normalized(self, normalized):
        candidates = [_spec_id(normalized)]
        if not normalized["parent_feature_ids"]:
            legacy = {k: v for k, v in normalized.items() if k != "parent_feature_ids"}
            candidates.append(_spec_id(legacy))
            if not legacy["checks"]:
                candidates.append(_spec_id({k: v for k, v in legacy.items() if k != "checks"}))
        for feature_id in candidates:
            if (self.root / f"{feature_id}.json").exists():
                return self._read_record(feature_id)
        return None

    def existing(self, spec):
        """Identify exact saved versions without executing or creating a method.

        Same code with different checks/parents/metadata is a different artifact,
        not evidence of better processing. ``code_hash`` exposes exact code reuse.
        """
        return self._existing_normalized(self._normalize_spec(spec))

    def save(self, spec, observation=None):
        normalized = self._normalize_spec(spec)
        existing = self._existing_normalized(normalized)
        if existing is not None:
            return existing
        feature_id = _spec_id(normalized)
        path = self.root / f"{feature_id}.json"
        example = observation if observation is not None else _synthetic_observation()
        example = self._with_inputs(normalized, example)
        diagnostic = None
        if 'input_scope' in normalized:
            diagnostic = scope_diagnostics(self, normalized, [example] + [c['observation'] for c in normalized['checks']])
            example = scoped_observation(example, normalized['input_scope'])
        first = self._execute(normalized["code"], example, **({"inputs": example["inputs"]} if "dependencies" in normalized else {}))
        second = self._execute(normalized["code"], example, **({"inputs": example["inputs"]} if "dependencies" in normalized else {}))
        contract = normalized.get("contract")
        if contract:
            first["value"] = normalize_result(first["value"], contract)
            second["value"] = normalize_result(second["value"], contract)
        if first["value"] != second["value"]:
            raise FeatureError("feature does not replay deterministically")
        for index, check in enumerate(normalized["checks"], start=1):
            try:
                check_input = (scoped_observation(check['observation'], normalized['input_scope'])
                               if 'input_scope' in normalized else check['observation'])
                actual = self._execute(normalized["code"], check_input,
                    **({"inputs": check["observation"].get("inputs", {})} if "dependencies" in normalized else {}))["value"]
            except FeatureError as error:
                raise KnownAnswerCheckError(index, check["expected"], worker_error=error) from None
            expected = check["expected"]
            if contract:
                actual, expected = normalize_result(actual, contract), normalize_result(expected, contract)
            from .numeric_checks import same_result
            if not same_result(actual, expected):
                raise KnownAnswerCheckError(index, check["expected"], actual)
        record = dict(normalized, id=feature_id, technical_status="replayed", record_format_version=5 if 'input_scope' in normalized else 4 if "dependencies" in normalized else 3 if contract else 2,
                      code_hash=hashlib.sha256(normalized["code"].encode("utf-8")).hexdigest(),
                      confinement=first["confinement"],
                      confinement_limit="Restricted Python plus process limits/audit; not a complete hostile-code OS sandbox",
                      replay_scope="two fresh processes on supplied/synthetic observation; declared checks; no psychological validity claim")
        if diagnostic is not None:
            record['measurement_diagnostics'] = diagnostic
        if first.get("execution_compatibility"):
            # Execution notes are metadata; original code and its frozen hash
            # include the declarations exactly as submitted by the agent.
            record["execution_compatibility"] = first["execution_compatibility"]
        with self._lock:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root,
                                             prefix=f"{feature_id}.", suffix=".tmp", delete=False) as stream:
                stream.write(json.dumps(record, ensure_ascii=False, indent=2))
                temporary = Path(stream.name)
            replace_file(temporary, path)
        return record

    def list(self):
        records = []
        with self._lock:
            for path in sorted(self.root.glob("f_*.json")):
                records.append(self._read_record(path.stem))
        return records

    def compute(self, feature_ids, observation, *, _stack=()):
        safe = clean_observation(observation)
        observation_hash = hashlib.sha256(json.dumps(safe, sort_keys=True, allow_nan=False).encode()).hexdigest()
        result = {}
        for feature_id in dict.fromkeys(feature_ids):
            if not _valid_id(feature_id):
                result[str(feature_id)] = {"value": None, "unit": None, "description": "",
                                           "quality": {"status": "error", "error": "invalid feature id"}}
                continue
            key = feature_id, observation_hash
            with self._lock:
                cached = self._cache.get(key)
            if cached is not None:
                result[feature_id] = json.loads(json.dumps(cached))
                continue
            record = {}
            try:
                if feature_id in _stack or len(_stack) >= 16:
                    raise FeatureError("feature dependency cycle or excessive depth")
                record = self._read_record(feature_id)
                prepared = self._with_inputs(record, safe, (*_stack, feature_id))
                if 'input_scope' in record:
                    prepared = scoped_observation(prepared, record['input_scope'])
                value = self._execute(record["code"], prepared,
                    **({"inputs": prepared["inputs"]} if "dependencies" in record else {}))["value"]
                if "contract" in record:
                    value = normalize_result(value, record["contract"])
                all_missing = value is None or isinstance(value, dict) and all(v is None for v in value.values())
                answer = {"value": value, **definition(record),
                          "quality": {"status": "missing" if all_missing else "ok"}}
                if "contract" in record:
                    identity = VERSION + feature_id + observation_hash
                    answer["evidence_id"] = "e_" + hashlib.sha256(identity.encode()).hexdigest()[:20]
            except (OSError, ValueError, KeyError) as exc:
                answer = {"value": None, "unit": record.get("unit"), "description": record.get("description", ""), **definition(record),
                          "quality": {"status": "error", "error": str(exc)[:400]}}
            result[feature_id] = json.loads(json.dumps(answer))
            with self._lock:
                # Bound cache memory; deterministic recipes can always be replayed.
                if len(self._cache) >= 10000:
                    self._cache.clear()
                self._cache[key] = answer
        return result
