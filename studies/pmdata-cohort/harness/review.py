"""Semantic review of a mechanism card before it enters the tree: code against description against claim.

The reviewer sees the card, the measurement record (code, description, input scope) and the pooled training
evidence; nothing about any participant. One DeepSeek request; the verdict and its cost are logged.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from psych_agent.billing import usage_cost_cny  # noqa: E402
from targets import render as render_target  # noqa: E402

URL = 'https://api.deepseek.com/v1/chat/completions'
SYSTEM = """You review one research card for a study of {{noun}} mechanisms across many people. You judge coherence,
not success. Decide PASS or REVISE on these points only.
For a DAY card (unit "day", a mechanism over days with a claim):
1. The measurement code does what its description says (fields, window, aggregation, missing rule).
2. The card's claim names the side of the person's cut that carries {{worse}} (worse_side), and the explanation (if kind is
   natural) predicts exactly that direction. A phenomenon card needs no account but must not pretend to one.
3. The title and explanation describe the measurement honestly (no stronger construct than what is measured).
A card may sit under a parent node, on one side of the parent's cut; the harness then applies the measurement
only to the days (or people) in that condition, which is given to you as "condition". This exemption covers the
condition only: the code is not expected to filter for it (a weekday filter is not required under a weekday
split), and a title or explanation that names the condition is correct, not a mismatch. Everything the
description says about the measurement itself (fields, window, aggregation, missing rule, the fit) must still be
implemented by the code; points 1 to 3 apply unchanged.
For a PERSON card (unit "person", a split of the people with no claim):
1. The profile code computes what its description says, one number per person from their days.
2. The title and explanation name the two kinds of people the cut separates honestly, and say why mechanisms might
   differ between them; they must not assert a {{noun}} difference between the groups as a finding.
Answer with one JSON object: {"decision": "pass" | "revise", "reason": "<one or two sentences>"}."""


def credential():
    key = os.environ.get('DEEPSEEK_API_KEY')
    if key:
        return key
    from psych_agent.application import credential as cred
    return cred('deepseek')


def review(card, record, evidence, log_path, condition=None):
    body = {'model': 'deepseek-flash', 'stream': False, 'reasoning_effort': 'low', 'thinking': {'type': 'enabled'},
            'messages': [{'role': 'system', 'content': render_target(SYSTEM)},
                         {'role': 'user', 'content': json.dumps({'card': card, 'condition': condition or 'root level: all days, all people',
                             ('profile' if card.get('unit') == 'person' else 'measurement'):
                                 {k: record.get(k) for k in ('name', 'description', 'unit', 'code', 'input_scope')},
                             'pooled_training_evidence': evidence}, ensure_ascii=False)}]}
    request = urllib.request.Request(URL, data=json.dumps(body).encode('utf-8'), method='POST', headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + credential()})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=300) as response:
        payload = json.loads(response.read().decode('utf-8'))
    text = payload['choices'][0]['message'].get('content') or ''
    try:
        start, end = text.index('{'), text.rindex('}') + 1
        verdict = json.loads(text[start:end])
        decision = verdict.get('decision') if verdict.get('decision') in ('pass', 'revise') else 'revise'
        reason = str(verdict.get('reason', ''))[:600]
    except (ValueError, AttributeError):
        decision, reason = 'revise', 'The reviewer gave no readable verdict; resubmit.'
    usage = payload.get('usage') or {}
    row = {'time': datetime.now(timezone.utc).isoformat(), 'decision': decision, 'reason': reason, 'usage': usage,
           'cny': usage_cost_cny(usage, datetime.now(timezone.utc).timestamp()) if usage else None, 'title': card.get('title')}
    with Path(log_path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {'decision': decision, 'reason': reason}
