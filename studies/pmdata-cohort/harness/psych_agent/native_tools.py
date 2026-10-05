"""OpenAI-compatible native tool transport; local dispatch validates arguments."""
from copy import deepcopy
import hashlib
import json


NATIVE_TOOL_PROTOCOL_VERSION = "deepseek-native-tools-v1"
QWEN_NATIVE_PROTOCOL_VERSION = "qwen-native-explicit-optional-types-v1"
ARGUMENT_JSON_GUIDANCE = ("Tool arguments must be a valid JSON object. Use null/true/false and literal arrays; "
    "Python None/True/False and expressions such as [0]*24 are invalid JSON. "
    "Python is allowed only inside the quoted code string. Fix the arguments; keep the native tool call.")
NATIVE_INSTRUCTION = (
    "使用本次请求提供的原生函数工具调用，一次只调用一个工具并等待结果。"
    "不要在普通回答中输出{tool,arguments}包装、工具调用列表或代码围栏。"
    "结束也调用本角色的finish工具；参数遵循该工具定义。")
_OLD_INSTRUCTIONS = (
    '每次只输出一个JSON对象 {"tool":"名称","arguments":{...}}。内部思考简短。',
    '每次只输出一个 JSON 对象：{"tool":"名称","arguments":{...}}。不要输出 Markdown 或长理由。',
    '返回一个JSON对象 {"tool":"...","arguments":{...}}，一次一个动作。',
    '你的输出现在受浅层 JSON schema 约束，仍为 {tool,arguments}，arguments 内容可自由构造。',
)
_DESCRIPTIONS = {
    "catalog": "Inspect the role's authorized data, method or model catalog.",
    "request_features": "Request an isolated feature agent to deliver reusable observations.",
    "inspect_feature": "Compute existing immutable features on authorized cases.",
    "submit_hypothesis": "Submit this role's psychological explanation or phenomenon for review.",
    "evaluate": "Request the shared blind development evaluation for submitted candidates.",
    "read_cases": "Read bounded pages of authorized development observations.",
    "develop_feature": "Check and save a reusable numeric feature method.",
    "compare_features": "Compare existing methods' computation quality and development diagnostics.",
    "run_analysis": "Write or reuse analyze(data) code, execute over complete authorized inputs, save and return results.",
    "str_replace_editor": "View, create, or edit Python source in the coder workspace. Keep Python fixtures and self_test asserts in the file.",
    "read_analysis": "Retrieve a saved analysis result or a selected result path/page without model recomputation.",
    "finish": "Finish this role's current task with saved IDs and a short limitation or lesson.",
}


class NativeProtocolError(ValueError):
    """Provider/history structure cannot be paired safely; never invent call IDs."""


class NativeActionError(ValueError):
    def __init__(self, category, native_message):
        super().__init__(category)
        self.category = category
        self.native_message = deepcopy(native_message)


def tools_for(purpose, schema, provider=None):
    if purpose == 'contrast_review_action':
        from .contrast_review import TOOL_SCHEMAS, TOOL_DESCRIPTIONS
        return [{'type': 'function', 'function': {'name': name,
                 'description': TOOL_DESCRIPTIONS[name], 'parameters': deepcopy(parameters)}}
                for name, parameters in TOOL_SCHEMAS.items()]
    # Lazy imports avoid the argument validator's dependency on Client helpers.
    from .client import _tool_envelope_tools
    allowed = _tool_envelope_tools(purpose, schema)
    if allowed is None:
        return None
    from .tool_contracts import MAIN_TOOL_SCHEMAS, FEATURE_TOOL_SCHEMAS
    registry = MAIN_TOOL_SCHEMAS if purpose == "explorer" else FEATURE_TOOL_SCHEMAS
    if not allowed.issubset(registry):
        raise NativeProtocolError("Native request schema names tools unavailable to this role")
    tools = [{"type": "function", "function": {"name": name,
             "description": _DESCRIPTIONS[name], "parameters": deepcopy(parameters)}}
            for name, parameters in registry.items() if name in allowed]
    if provider == "qwen":
        # This API produced quoted JSON for nullable anyOf fields. Present the
        # concrete optional type instead; omission already means unspecified.
        # Local validation retains the full contract and never coerces replies.
        for tool in tools:
            parameters = tool["function"]["parameters"]
            for name, field in list(parameters.get("properties", {}).items()):
                branches = field.get("anyOf", [])
                nonnull = [item for item in branches if item.get("type") != "null"]
                if (name not in parameters.get("required", []) and len(branches) == 2
                        and len(nonnull) == 1):
                    parameters["properties"][name] = {**nonnull[0], "description":
                        "Optional. Omit when unspecified; otherwise use the native JSON type, never a quoted JSON string."}
    return tools


def _system_text(text):
    # Dataset context is supplied verbatim. Replace only known transport
    # declarations in the role-owned prefix, including resumed/compacted prompts.
    boundaries = [text.find(marker) for marker in ("【Dataset Skill / 人群背景】", "\nDataset context:\n")]
    boundary = min((index for index in boundaries if index >= 0), default=len(text))
    prefix, rest = text[:boundary], text[boundary:]
    for old in _OLD_INSTRUCTIONS:
        prefix = prefix.replace(old, NATIVE_INSTRUCTION)
    if NATIVE_INSTRUCTION not in prefix:
        prefix += "\n\n" + NATIVE_INSTRUCTION + "\n"
    if ARGUMENT_JSON_GUIDANCE not in prefix:
        prefix += "\n" + ARGUMENT_JSON_GUIDANCE + "\n"
    return prefix + rest


def canonical_assistant(message):
    if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
        raise NativeProtocolError("Native assistant message has an invalid role")
    content, reasoning = message.get("content"), message.get("reasoning_content")
    if content is not None and not isinstance(content, str):
        raise NativeProtocolError("Native assistant content must be text")
    if reasoning is not None and not isinstance(reasoning, str):
        raise NativeProtocolError("Native assistant reasoning must be text")
    result = {"role": "assistant", "content": content or "", "reasoning_content": reasoning or ""}
    calls = message.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise NativeProtocolError("Native tool_calls must be a list")
    ids = set()
    clean = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if (not isinstance(call, dict) or call.get("type") != "function"
                or not isinstance(call.get("id"), str) or not call["id"] or call["id"] in ids
                or not isinstance(function, dict) or not isinstance(function.get("name"), str)
                or not function["name"] or not isinstance(function.get("arguments"), str)):
            raise NativeProtocolError("Native function call requires a unique ID, name and argument string")
        ids.add(call["id"])
        clean.append({"id": call["id"], "type": "function", "function": {
            "name": function["name"], "arguments": function["arguments"]}})
    if clean:
        result["tool_calls"] = clean
    return result


def wire_messages(messages):
    """Project stored messages and verify all retained native call/result pairs."""
    wire, pending, used = [], set(), set()
    for source in messages:
        if not isinstance(source, dict) or not isinstance(source.get("content"), str):
            raise NativeProtocolError("Stored message must have textual content")
        call_id = source.get("native_tool_call_id")
        if call_id is not None:
            if (source.get("role") not in ("user", "tool") or not isinstance(call_id, str)
                    or call_id not in pending or source.get("native_message") is not None):
                raise NativeProtocolError("Native tool result has no matching pending call")
            pending.remove(call_id)
            wire.append({"role": "tool", "tool_call_id": call_id, "content": source["content"] or "(no output)"})
            continue
        if pending:
            raise NativeProtocolError("Native assistant calls require all tool results before another message")
        if source.get("native_message") is not None:
            if source.get("role") != "assistant":
                raise NativeProtocolError("Only assistant messages can carry native_message")
            message = canonical_assistant(source["native_message"])
            ids = {call["id"] for call in message.get("tool_calls", [])}
            if ids & used:
                raise NativeProtocolError("Native history reuses a call ID")
            pending, used = ids, used | ids
        else:
            role = source.get("role")
            if role not in ("system", "user", "assistant"):
                raise NativeProtocolError("Unpaired tool role is not valid native history")
            message = {"role": role, "content": _system_text(source["content"]) if role == "system" else source["content"]}
        wire.append(message)
    if pending:
        raise NativeProtocolError("Native history ends with unanswered tool calls")
    if not any(message["role"] == "system" for message in wire):
        wire.insert(0, {"role": "system", "content": NATIVE_INSTRUCTION})
    return wire


def project_response(message, *, allow_redundant_closer=False):
    """Preserve native response, projecting only one action for old dispatchers."""
    from .client import _strict_json
    native = canonical_assistant(message)
    calls = native.get("tool_calls", [])
    if len(calls) != 1:
        raise NativeActionError("no_tool_call" if not calls else "multiple_tool_calls", native)
    call = calls[0]
    raw = call["function"]["arguments"]
    error = None
    normalized = False
    try:
        arguments = _strict_json(raw)
    except json.JSONDecodeError as failure:
        # A complete strict object followed by one unmatched closing brace has
        # unambiguous content. Never repair missing braces, multiple values,
        # duplicate fields, expressions, or trailing text. Preserve wire text.
        prefix = raw[:failure.pos]
        if allow_redundant_closer and failure.msg == "Extra data" and raw[failure.pos:].strip() == "}":
            try:
                arguments = _strict_json(prefix)
                normalized = isinstance(arguments, dict)
            except (ValueError, TypeError, RecursionError, OverflowError):
                arguments = raw
            if not normalized:
                arguments = raw
                error = "arguments: invalid JSON; provide one argument object"
        else:
            arguments = raw
            error = "arguments: invalid JSON; provide one argument object"
    except (ValueError, TypeError, RecursionError, OverflowError):
        # The same raw argument string goes to the ordinary argument validator;
        # it cannot be executed as an object and remains paired to its real ID.
        arguments = raw
        error = "arguments: invalid JSON; provide one argument object"
    if error is None and not isinstance(arguments, dict):
        error = "arguments: expected one object"
    result = {"content": json.dumps({"tool": call["function"]["name"], "arguments": arguments},
                                   ensure_ascii=False, allow_nan=False),
              "native_message": native, "native_tool_call_id": call["id"]}
    if error:
        result["argument_error"] = error
    if normalized:
        result["argument_normalization"] = "single_redundant_final_brace_v1"
    return result


def rejected_messages(native_message, *, correction):
    """Close every genuine rejected call without dispatching it, retaining CoT."""
    native = canonical_assistant(native_message)
    result = [{"role": "assistant", "content": native["content"], "native_message": native}]
    for call in native.get("tool_calls", []):
        result.append({"role": "user", "native_tool_call_id": call["id"], "content":
            'Tool result: {"error":"Only one native tool call is allowed per decision; this call was not executed","executed":false}'})
    if correction:
        result.append({"role": "user", "content":
            "The previous response did not provide exactly one native tool action; no tool was executed. "
            "Use exactly one of the provided native function tools now, with its argument object. "
            "Do not write a JSON wrapper or multiple calls in text. Use finish if this task should end."})
    return result


def request_identity(base, purpose, schema, messages=None):
    tools = tools_for(purpose, schema, base.get("provider"))
    if tools is None:
        return deepcopy(base)
    version = QWEN_NATIVE_PROTOCOL_VERSION if base.get("provider") == "qwen" else NATIVE_TOOL_PROTOCOL_VERSION
    result = {**deepcopy(base), "native_tool_protocol": version, "tools": tools}
    if base.get("provider") == "qwen":
        result["parallel_tool_calls"] = False
    if messages is not None:
        encoded = json.dumps(wire_messages(messages), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        result["wire_messages_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result
