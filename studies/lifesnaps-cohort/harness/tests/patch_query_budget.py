"""One-off patch (2026-10-03): the study's allowance of pooled results (user: at most 100 calls that return new
pooled statistics; every reply says how many remain) and the wording change from phases to kinds of action."""
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]


def swap(path, old, new):
    p = HARNESS / path
    s = p.read_text(encoding='utf-8')
    if new in s:
        return print(path, 'already patched')
    assert s.count(old) == 1, (path, s.count(old))
    p.write_text(s.replace(old, new), encoding='utf-8')
    print(path, 'patched')


swap('mcp_server.py',
     "NESTED = {'spec', 'bindings', 'params', 'card', 'input_scope', 'cut', 'parameters', 'measurement_ids'}\n",
     "NESTED = {'spec', 'bindings', 'params', 'card', 'input_scope', 'cut', 'parameters', 'measurement_ids'}\n"
     "QUERY_LIMIT = 100              # calls that return new pooled statistics, for the whole study\n"
     "COUNTED = {'observe', 'screen', 'measurement_summary', 'save_measurement', 'assess_card', 'create_node', 'revise_node'}\n")
swap('mcp_server.py',
     "        self.pool = ThreadPoolExecutor(max_workers=4)\n\n    def send(self, message):",
     "        self.pool = ThreadPoolExecutor(max_workers=4)\n"
     "        self.budget_path = root / 'query-budget.json'\n"
     "        self.used = json.loads(self.budget_path.read_text(encoding='utf-8'))['used'] if self.budget_path.exists() else 0\n"
     "\n"
     "    def charge(self, name, delta=1):\n"
     "        \"\"\"One unit per call that returns new pooled statistics; refused when the study's allowance is spent.\"\"\"\n"
     "        if name not in COUNTED:\n"
     "            return\n"
     "        with self.log_lock:\n"
     "            if delta > 0 and self.used >= QUERY_LIMIT:\n"
     "                raise ValueError(f'The allowance of {QUERY_LIMIT} pooled results for this study is spent. '\n"
     "                                 'Register what you can with what you already know, or call finish.')\n"
     "            self.used = max(0, self.used + delta)\n"
     "            self.budget_path.write_text(json.dumps({'used': self.used, 'limit': QUERY_LIMIT}), encoding='utf-8')\n"
     "\n"
     "    def send(self, message):")
swap('mcp_server.py',
     "        started = time.time()\n"
     "        try:\n"
     "            result = self.call(name, args)\n"
     "            text, error = json.dumps(result, ensure_ascii=False, default=str), False\n"
     "        except Exception as exc:\n"
     "            text = json.dumps({'exception': type(exc).__name__, 'message': str(exc)[:1500],\n"
     "                               'expected': 'Correct the argument or code using this feedback; nothing was changed.'}, ensure_ascii=False)\n"
     "            error = True\n",
     "        started = time.time()\n"
     "        try:\n"
     "            self.charge(name)\n"
     "            try:\n"
     "                result = self.call(name, args)\n"
     "            except Exception:\n"
     "                self.charge(name, -1)             # nothing came back: the unit is given back\n"
     "                raise\n"
     "            if isinstance(result, dict):\n"
     "                result['pooled_results_remaining'] = QUERY_LIMIT - self.used\n"
     "            text, error = json.dumps(result, ensure_ascii=False, default=str), False\n"
     "        except Exception as exc:\n"
     "            text = json.dumps({'exception': type(exc).__name__, 'message': str(exc)[:1500],\n"
     "                               'expected': 'Correct the argument or code using this feedback; nothing was changed.',\n"
     "                               'pooled_results_remaining': QUERY_LIMIT - self.used}, ensure_ascii=False)\n"
     "            error = True\n")
swap('docs/task.md',
     "6. Call finish when the tree is as good as you can make it or when work stops improving it. Your budget is money;\n"
     "   work economically, and prefer a few well-measured mechanisms to many weak ones.",
     "6. Call finish when the tree is as good as you can make it or when work stops improving it. Your budget is money\n"
     "   and 100 pooled results for the whole study: every call that returns new pooled statistics (observe, screen,\n"
     "   measurement_summary, save_measurement, assess_card, create_node, revise_node) spends one, and every reply tells\n"
     "   you how many remain. Work economically, and prefer a few well-measured mechanisms to many weak ones.")
swap('docs/task.md', "# How to work\n",
     "# How to work\n\nObservation and mechanism work are two kinds of action, not two phases: you may observe at any time, and\nwhat comes back is always pooled.\n")
swap('docs/system-main.md', "exhausted; the tree at that moment is the deliverable.",
     "exhausted or the allowance of 100 pooled results is spent; the tree at that moment is the deliverable.")
swap('docs/research-statistics.md',
     "# Observation and measurement are two phases\n\nObservation finds mechanisms; measurement decides whether a mechanism qualifies. Keep them apart.",
     "# Observation and measurement are two kinds of action\n\nObservation finds mechanisms; measurement decides whether a mechanism qualifies. You may observe at any time;\nevery call that returns new pooled statistics spends one of the study's 100.")
