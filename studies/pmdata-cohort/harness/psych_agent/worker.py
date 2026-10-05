"""Bounded numeric recipe worker. Invoked with python -I -S, JSON on stdin.

Defense in depth: restricted numeric Python, fresh process, an audit deny-list,
wall deadline, Linux rlimits / Windows Job Object limits. This is not a complete
hostile-code OS sandbox; cluster deployment should additionally isolate the user
account/container if exposing code from untrusted third parties.

Bare single-name ``import math`` and ``import statistics`` are compatible no-op
declarations of the existing restricted namespaces, including inside functions.
Only their executable AST statements become Pass; saved source/hash/checks stay
unchanged. Aliases, from-imports and all other imports remain forbidden. This
does not enable Python's importer or bind a real unrestricted module.
Names declared by these imports cannot be rebound or used as parameters in the
recipe, so removing a declaration cannot expose a different local/global value.
"""
from __future__ import annotations

import ast
import json
import math
import os
import statistics
import sys
import types

MAX_CODE = 20000
MAX_OUTPUT_ITEMS = 32
MATH_NAMES = {"acos", "asin", "atan", "atan2", "ceil", "comb", "copysign", "cos", "degrees",
              "dist", "e", "exp", "expm1", "fabs", "floor", "fmod", "fsum", "gcd", "hypot",
              "isclose", "isfinite", "isinf", "isnan", "log", "log10", "log1p", "log2", "pi",
              "pow", "prod", "radians", "remainder", "sin", "sqrt", "tan", "tau", "trunc"}
STAT_NAMES = {"mean", "fmean", "median", "median_low", "median_high", "mode", "multimode",
              "pstdev", "pvariance", "stdev", "variance", "quantiles", "harmonic_mean",
              "geometric_mean", "correlation", "covariance", "linear_regression"}
METHODS = {"get", "keys", "values", "items", "copy", "append", "extend", "count", "index",
           "sort", "pop", "setdefault", "update", "clear", "insert", "remove", "reverse",
           "startswith", "endswith", "lower", "upper", "strip", "lstrip", "rstrip", "split",
           "rsplit", "replace", "join", "find", "isnumeric", "isdigit", "isalpha", "isalnum",
           "intersection", "union", "difference", "issubset", "issuperset", "add", "discard"}
SAFE_BUILTINS = {name: value for name, value in {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "float": float, "int": int, "isinstance": isinstance, "len": len, "list": list,
    "max": max, "min": min, "range": range, "reversed": reversed, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "ValueError": ValueError, "TypeError": TypeError, "ZeroDivisionError": ZeroDivisionError, "AssertionError": AssertionError,
}.items()}
ALLOWED_NODES = {
    "Module", "FunctionDef", "arguments", "arg", "Return", "Assign", "AnnAssign", "AugAssign",
    "Expr", "If", "IfExp", "For", "While", "Break", "Continue", "Pass", "Raise", "Try", "Assert",
    "ExceptHandler", "Name", "Load", "Store", "Constant", "List", "Tuple", "Dict", "Set",
    "BinOp", "UnaryOp", "BoolOp", "Compare", "Call", "keyword", "Attribute", "Subscript",
    "Slice", "ListComp", "SetComp", "DictComp", "GeneratorExp", "comprehension", "Lambda",
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow", "UAdd", "USub", "Not",
    "And", "Or", "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE", "Is", "IsNot", "In", "NotIn",
}

PRELOADED_IMPORT_POLICY = "bare-preloaded-noop-v1"


# ---------------------------------------------------------------- curated analysis functions ("import ml")
# Pure Python so they run under -I -S with the same confinement; lists in, JSON numbers and small dicts out.
# Cohort study, 2026-10-03: the researcher has no library access, so a few trusted methods are exposed by name.
def _clean_xy(xs, ys):
    pairs = [(float(a), float(b)) for a, b in zip(xs, ys)
             if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))]
    return [a for a, _ in pairs], [b for _, b in pairs]


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def ml_corr(xs, ys):
    """Pearson correlation of two lists (None and non-finite pairs dropped); None with fewer than 3 pairs."""
    xs, ys = _clean_xy(xs, ys)
    if len(xs) < 3:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / math.sqrt(sxx * syy)


def ml_spearman(xs, ys):
    """Spearman rank correlation (average ranks for ties); None with fewer than 3 pairs."""
    xs, ys = _clean_xy(xs, ys)
    if len(xs) < 3:
        return None
    return ml_corr(_ranks(xs), _ranks(ys))


def ml_quantile(xs, q):
    """Linear-interpolation quantile of a list, q in [0, 1]; None when empty."""
    xs = sorted(float(a) for a in xs if a is not None and math.isfinite(float(a)))
    if not xs:
        return None
    q = min(1.0, max(0.0, float(q)))
    pos = q * (len(xs) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def ml_quantile_of(xs, value):
    """The within-person position of a value: the share of xs at or below it (0..1). Report thresholds in this
    relative form, since every person's cut is fitted on their own scale."""
    xs = [float(a) for a in xs if a is not None and math.isfinite(float(a))]
    if not xs or value is None:
        return None
    return sum(a <= float(value) for a in xs) / len(xs)


def _rows(X):
    rows = []
    for r in X:
        rows.append([float(v) for v in (r if isinstance(r, (list, tuple)) else [r])])
    return rows


def _solve(A, b, ridge=1e-8):
    """Gaussian elimination with a small ridge on the diagonal."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        M[i][i] += ridge
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-12:
            raise ValueError("singular design matrix")
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                for c in range(i, n + 1):
                    M[r][c] -= f * M[i][c]
    return [M[i][n] / M[i][i] for i in range(n)]


def ml_ols(X, y):
    """Least squares y ~ intercept + X; X a list of numbers or of rows. Returns intercept, coef_0.., r2, n."""
    rows, ys = [], []
    for r, t in zip(_rows(X), y):
        if t is None or not math.isfinite(float(t)) or any(not math.isfinite(v) for v in r):
            continue
        rows.append(r)
        ys.append(float(t))
    if len(rows) < len(rows[0]) + 2 if rows else True:
        return None
    k = len(rows[0])
    D = [[1.0] + r for r in rows]
    A = [[sum(D[i][a] * D[i][b] for i in range(len(D))) for b in range(k + 1)] for a in range(k + 1)]
    bvec = [sum(D[i][a] * ys[i] for i in range(len(D))) for a in range(k + 1)]
    beta = _solve(A, bvec)
    pred = [sum(beta[j] * D[i][j] for j in range(k + 1)) for i in range(len(D))]
    my = sum(ys) / len(ys)
    sst = sum((t - my) ** 2 for t in ys)
    sse = sum((t - p) ** 2 for t, p in zip(ys, pred))
    out = {"intercept": beta[0], "r2": 1 - sse / sst if sst > 0 else 0.0, "n": len(ys)}
    for j in range(k):
        out[f"coef_{j}"] = beta[j + 1]
    return out


def ml_logistic(X, y, iterations=25):
    """Logistic regression of a 0/1 target on X by iteratively reweighted least squares with a small ridge.
    Returns intercept, coef_0.., accuracy (in-sample), n."""
    rows, ys = [], []
    for r, t in zip(_rows(X), y):
        if t is None or any(not math.isfinite(v) for v in r):
            continue
        rows.append(r)
        ys.append(1.0 if float(t) > 0.5 else 0.0)
    if len(rows) < 8 or not rows or sum(ys) in (0, len(ys)):
        return None
    k = len(rows[0])
    D = [[1.0] + r for r in rows]
    beta = [0.0] * (k + 1)
    for _ in range(iterations):
        z = [min(30.0, max(-30.0, sum(beta[j] * D[i][j] for j in range(k + 1)))) for i in range(len(D))]
        p = [1 / (1 + math.exp(-v)) for v in z]
        w = [max(1e-6, pi * (1 - pi)) for pi in p]
        A = [[sum(w[i] * D[i][a] * D[i][b] for i in range(len(D))) + (1e-4 if a == b and a > 0 else 0.0)
              for b in range(k + 1)] for a in range(k + 1)]
        g = [sum((ys[i] - p[i]) * D[i][a] for i in range(len(D))) - (1e-4 * beta[a] if a > 0 else 0.0) for a in range(k + 1)]
        step = _solve(A, g)
        beta = [b + s for b, s in zip(beta, step)]
        if max(abs(s) for s in step) < 1e-6:
            break
    z = [sum(beta[j] * D[i][j] for j in range(k + 1)) for i in range(len(D))]
    acc = sum((v > 0) == (t > 0.5) for v, t in zip(z, ys)) / len(ys)
    out = {"intercept": beta[0], "accuracy": acc, "n": len(ys)}
    for j in range(k):
        out[f"coef_{j}"] = beta[j + 1]
    return out


def ml_tree(X, y, max_depth=2, min_leaf=4):
    """A shallow regression tree on a numeric target (e.g. the stress answer): at each node the feature and
    threshold that most reduce the squared error, with at least min_leaf rows per side. Returns nested dicts:
    n, mean, and split {feature, threshold, left, right}. Depth at most 2."""
    max_depth = max(1, min(2, int(max_depth)))
    rows, ys = [], []
    for r, t in zip(_rows(X), y):
        if t is None or any(not math.isfinite(v) for v in r):
            continue
        rows.append(r)
        ys.append(float(t))
    if not rows:
        return None

    def node(idx, depth):
        vals = [ys[i] for i in idx]
        mean = sum(vals) / len(vals)
        out = {"n": len(idx), "mean": mean}
        if depth >= max_depth or len(idx) < 2 * min_leaf:
            return out
        base = sum((v - mean) ** 2 for v in vals)
        best = None
        for j in range(len(rows[0])):
            order = sorted(idx, key=lambda i: rows[i][j])
            xs = [rows[i][j] for i in order]
            ts = [ys[i] for i in order]
            left_sum = left_sq = 0.0
            total_sum = sum(ts)
            total_sq = sum(t * t for t in ts)
            for c in range(1, len(order)):
                left_sum += ts[c - 1]
                left_sq += ts[c - 1] ** 2
                if c < min_leaf or len(order) - c < min_leaf or xs[c - 1] == xs[c]:
                    continue
                right_sum, right_sq = total_sum - left_sum, total_sq - left_sq
                sse = (left_sq - left_sum ** 2 / c) + (right_sq - right_sum ** 2 / (len(order) - c))
                if best is None or sse < best[0]:
                    best = (sse, j, (xs[c - 1] + xs[c]) / 2, order[:c], order[c:])
        if best is None or best[0] >= base - 1e-12:
            return out
        _, j, thr, left, right = best
        out["split"] = {"feature": j, "threshold": thr, "left": node(left, depth + 1), "right": node(right, depth + 1)}
        return out
    return node(list(range(len(rows))), 0)


def ml_mann_whitney(a, b):
    """Mann-Whitney U of two lists with a normal approximation (ties handled by average ranks).
    Returns u, z (positive when a tends to be larger), p_two_sided_approx, n_a, n_b."""
    a = [float(v) for v in a if v is not None and math.isfinite(float(v))]
    b = [float(v) for v in b if v is not None and math.isfinite(float(v))]
    if len(a) < 2 or len(b) < 2:
        return None
    ranks = _ranks(a + b)
    ra = sum(ranks[:len(a)])
    u = ra - len(a) * (len(a) + 1) / 2
    mu = len(a) * len(b) / 2
    sigma = math.sqrt(len(a) * len(b) * (len(a) + len(b) + 1) / 12)
    z = (u - mu) / sigma if sigma > 0 else 0.0
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return {"u": u, "z": z, "p_two_sided_approx": p, "n_a": len(a), "n_b": len(b)}


ML_FUNCTIONS = {"corr": ml_corr, "spearman": ml_spearman, "quantile": ml_quantile, "quantile_of": ml_quantile_of, "ols": ml_ols,
                "logistic": ml_logistic, "tree": ml_tree, "mann_whitney": ml_mann_whitney, "rank": _ranks}
ML_NAMES = set(ML_FUNCTIONS)
PRELOADED_MODULES = {"math", "statistics", "ml"}


class _PreloadedImportDeclarations(ast.NodeTransformer):
    def __init__(self):
        self.names = set()

    def visit_Import(self, node):
        if (len(node.names) == 1 and node.names[0].name in PRELOADED_MODULES
                and node.names[0].asname is None):
            self.names.add(node.names[0].name)
            # Pass also keeps an otherwise empty if/try/function body valid.
            return ast.copy_location(ast.Pass(), node)
        return node  # The unchanged AST allow-list rejects every other import.


def validate_code(code, entrypoint="compute"):
    if not isinstance(code, str) or not code or len(code) > MAX_CODE:
        raise ValueError("code must contain 1..20000 characters")
    tree = ast.parse(code)
    declarations = _PreloadedImportDeclarations()
    tree = declarations.visit(tree)
    tree.redundant_preloaded_imports = sorted(declarations.names)
    if entrypoint not in ("compute", "analyze"):
        raise ValueError("unknown program entrypoint")
    compute = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entrypoint]
    if len(compute) != 1 or len(compute[0].args.args) != 1:
        raise ValueError(f"define exactly one {entrypoint}(data) function")
    for node in ast.walk(tree):
        if type(node).__name__ not in ALLOWED_NODES:
            raise ValueError(f"unsupported numeric Python construct: {type(node).__name__}")
        binding = None
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            binding = node.id
        elif isinstance(node, ast.arg):
            binding = node.arg
        elif isinstance(node, (ast.FunctionDef, ast.ExceptHandler)):
            binding = node.name
        if binding in declarations.names:
            raise ValueError(f"preloaded import name cannot be rebound or used as a parameter: {binding}")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in {
                "open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr",
                "globals", "locals", "vars", "dir", "type", "object", "input", "help", "breakpoint"}):
            raise ValueError(f"unavailable name: {node.id}")
        if isinstance(node, (ast.FunctionDef, ast.arg)):
            name = node.name if isinstance(node, ast.FunctionDef) else node.arg
            if name.startswith("__"):
                raise ValueError("dunder names are unavailable")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise ValueError("decorators are unavailable")
        if isinstance(node, ast.Attribute):
            if node.attr not in METHODS | MATH_NAMES | STAT_NAMES | ML_NAMES:
                raise ValueError(f"unavailable attribute: {node.attr}")
            if isinstance(node.ctx, ast.Store):
                raise ValueError("attribute assignment is unavailable")
    return tree


def _windows_limits(memory_bytes, cpu_seconds):
    import ctypes
    from ctypes import wintypes
    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                     "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]
    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    limits = EXTENDED()
    limits.BasicLimitInformation.LimitFlags = 0x2 | 0x8 | 0x100 | 0x2000
    limits.BasicLimitInformation.PerProcessUserTimeLimit = int(cpu_seconds * 10_000_000)
    limits.BasicLimitInformation.ActiveProcessLimit = 1
    limits.ProcessMemoryLimit = memory_bytes
    if not job or not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise RuntimeError("Windows Job Object resource limit setup failed")
    if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        raise RuntimeError("Windows Job Object assignment failed")
    # Keep the handle open for this worker's lifetime; KILL_ON_JOB_CLOSE is enforced on exit.
    return job


def _limits(memory_mb=384, cpu_seconds=3):
    memory_bytes = int(memory_mb) * 1024 * 1024
    if os.name == "nt":
        return _windows_limits(memory_bytes, cpu_seconds), "windows_job+audit+restricted_ast"
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    return None, "linux_rlimit+audit+restricted_ast"


def _audit(event, args):
    if (event == "open" or event == "import" or event.startswith(("socket.", "subprocess.", "ctypes.", "winreg."))
            or event.startswith(("os.system", "os.exec", "os.spawn", "os.fork", "os.remove", "os.rename",
                                 "os.mkdir", "os.rmdir", "os.listdir", "os.scandir", "os.link", "os.symlink"))):
        raise PermissionError("feature worker prohibits filesystem, network and process access")


def validate_value(value):
    def scalar(item):
        return item is None or (isinstance(item, (int, float)) and not isinstance(item, bool)
                                and math.isfinite(item))
    if scalar(value):
        return value
    if isinstance(value, dict) and len(value) <= MAX_OUTPUT_ITEMS:
        if all(isinstance(k, str) and len(k) <= 80 and scalar(v) for k, v in value.items()):
            return value
    raise ValueError("compute must return a finite number/null or <=32 named finite numbers/null")


def main():
    try:
        raw = sys.stdin.buffer.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("worker input exceeds 16 MiB")
        payload = json.loads(raw)
        analysis = payload.get("mode") == "analysis"
        entrypoint = "analyze" if analysis else "compute"
        tree = validate_code(payload["code"], entrypoint)
        bytecode = compile(tree, "<feature>", "exec")
        handle, confinement = _limits()
        environment = {"__builtins__": SAFE_BUILTINS,
                       "math": types.SimpleNamespace(**{n: getattr(math, n) for n in MATH_NAMES}),
                       "statistics": types.SimpleNamespace(**{n: getattr(statistics, n) for n in STAT_NAMES
                                                             if hasattr(statistics, n)}),
                       "ml": types.SimpleNamespace(**ML_FUNCTIONS)}
        sys.addaudithook(_audit)
        exec(bytecode, environment)
        test_status = "not_provided"
        if analysis and "self_test" in environment:
            environment["self_test"]()
            test_status = "completed"
        value = environment[entrypoint](payload["observation"])
        if analysis:
            validate_analysis_value(value)
        else:
            value = validate_value(value)
        answer = {"ok": True, "value": value, "confinement": confinement}
        if analysis:
            answer["self_test_status"] = test_status
        if tree.redundant_preloaded_imports:
            answer["execution_compatibility"] = {
                "preloaded_import_policy": PRELOADED_IMPORT_POLICY,
                "redundant_imports": tree.redundant_preloaded_imports}
    except BaseException as exc:
        tb, line = exc.__traceback__, None
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == "<feature>":
                line = tb.tb_lineno
            tb = tb.tb_next
        answer = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:350]}" + (f" (program line {line})" if line else "")}
    sys.stdout.write(json.dumps(answer, ensure_ascii=False, allow_nan=False))
    sys.stdout.flush()


def validate_analysis_value(value, depth=0):
    """Analysis results are JSON tables/objects, not single-day numeric features."""
    if depth > 12:
        raise ValueError("analysis output exceeds 12 nesting levels")
    if value is None or isinstance(value, (str, bool, int)):
        pass
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("analysis output contains a non-finite number")
    elif isinstance(value, (list, dict)):
        if isinstance(value, dict) and any(not isinstance(k, str) for k in value):
            raise ValueError("analysis object keys must be strings")
        for item in (value.values() if isinstance(value, dict) else value):
            validate_analysis_value(item, depth + 1)
    else:
        raise ValueError("analysis must return JSON values")
    if depth == 0 and len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode()) > 1024 * 1024:
        raise ValueError("analysis result exceeds 1 MiB; return aggregates or selected fields")
    return value


if __name__ == "__main__":
    main()
