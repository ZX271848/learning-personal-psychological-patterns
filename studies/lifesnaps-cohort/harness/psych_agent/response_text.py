"""Short response guidance with generous local prose tolerance.

The word guard is intentionally a coarse whitespace count, not a tokenizer or
an exact writing-quality test. Types, enums, IDs and executable code have their
own contracts. This does not change inference token or context budgets.
"""
from copy import deepcopy
import re

PROMPT_WORD_LIMIT = 300
REASONING_WORD_LIMIT = 500
LOCAL_WORD_LIMIT = 3000
DIRECT_RESPONSE_INSTRUCTION = """Use the simplest, shortest, most direct reasoning sufficient for this task. Once a decision or tool call is justified, execute it immediately. Do not repeatedly reconsider settled alternatives, narrate routine checks, or restate instructions. Answer clearly, concisely and directly; preserve required fields, evidence and uncertainty. There is no word quota. 最简洁、最直接地思考，清晰、简洁、直接地执行任务；依据足够就行动，不反复推演已解决的问题。"""
BOUNDED_RESPONSE_INSTRUCTION = """【Response length / 回答长度】
For each response, use at most 500 words for internal reasoning and at most 300 words for final explanatory prose, counted separately. Clarity and concision come first: prefer substantially fewer words whenever sufficient; never exceed either limit. These are ceilings, not targets to fill.
This paragraph replaces earlier writing-length limits in a saved context, including per-field character limits. Structural requirements and separate executable-code constraints remain in force.
Once the available evidence is sufficient for the next decision or tool call, produce it immediately. Do not repeat alternatives, restate source documents, narrate every check, or add an audit essay. Uncertainty can be stated briefly without resolving every possibility.
Executable code, necessary test fixtures, JSON keys/structure and reference IDs do not count as prose words. Keep them concise but complete. Return all required fields or the one required tool call; do not add a length-report field. Preserve your role's research obligations and existing uncertainty distinctions.
每次内部推理最多500词，最终回答的说明文字最多300词，分别计算；保证清晰的情况下尽可能简洁，鼓励更少，禁止超过各自上限。代码、必要测试数据、JSON结构和引用ID另算。"""

RESPONSE_LENGTH_INSTRUCTION = """【Clear, concise reasoning / 清晰简洁】
Analyze and reason clearly and unambiguously. Be as concise as possible while preserving the distinctions, evidence, uncertainty and code needed for the task. There is no fixed word quota to fill or meet.
Once the evidence is sufficient for the next decision or tool call, proceed. Avoid repeated alternatives, source-document restatements, progress narration and audit essays. Return the required fields or tool call completely; clarity and correctness take priority over brevity.
在清晰、无歧义的分析和思考下，越简洁越好；保留必要依据与不确定性，不为追求短而省略关键区别，也不重复说明已经明确的内容。"""

PROSE_FIELDS = frozenset({
    "basis", "note", "lesson", "explanation", "portrait", "revision_request",
    "critical_point", "change_summary", "description", "question", "reason",
    "appeal", "disagreement", "disagreements", "guidance", "summary",
    "limitation", "limitations", "experience", "critical", "recommendation",
})


def word_count(value):
    return len(value.split())


def check_prose_text(value):
    return isinstance(value, str) and word_count(value) <= LOCAL_WORD_LIMIT


def is_prose_path(path):
    names = re.findall(r"(?:^|\.)([A-Za-z_]\w*)", path)
    return bool(names and names[-1] in PROSE_FIELDS)


def prepare_response_schema(schema):
    """Keep structure strict while removing character caps on prose fields."""
    result = deepcopy(schema)

    def walk(node, prose=False):
        if not isinstance(node, dict):
            return
        if prose and (node.get("type") == "string" or "maxLength" in node):
            node.pop("maxLength", None)
            # Nonempty prose remains nonempty; no other character-size bound.
            if node.get("minLength", 0) > 1:
                node["minLength"] = 1
            node["description"] = "Be clear, unambiguous and as concise as possible without omitting necessary meaning."
        for key, value in node.get("properties", {}).items():
            walk(value, key in PROSE_FIELDS)
        for value in node.get("anyOf", []):
            walk(value, prose)
        if "items" in node:
            walk(node["items"], prose)

    walk(result)
    return result
