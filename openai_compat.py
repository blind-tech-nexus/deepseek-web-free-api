#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
OpenAI / Anthropic wire-format compatibility for the DeepSeek web API.

The reverse-engineered web chat is a single string in, single string out
interface, so this module owns everything that converts the OpenAI Chat
Completions, Responses, legacy Completions and Anthropic Messages request
formats into one prompt, and converts the answer back into structured objects:

* strict request validation with OpenAI-shaped errors,
* system/developer instruction handling and conversation transcripts,
* prompt-emulated tool calling (declare, parse, and re-emit as `tool_calls`),
* structured output (`response_format`, `text.format`),
* response objects, chat chunks and streaming event payloads.
'''

import base64
import gzip
import hashlib
import json
import os
import re
import time
import uuid

DEFAULT_MODEL = "deepseek-flash"

MODEL_CATALOG = (
    ("deepseek-flash", "DeepSeek V4.1 Flash - fast replies, thinking off"),
    ("deepseek-flash-think", "DeepSeek V4.1 Flash - reasoning / DeepThink"),
    ("deepseek-v4-pro", "DeepSeek V4 Pro - expert model, thinking off"),
    ("deepseek-v4-pro-think", "DeepSeek V4 Pro - expert model with reasoning"),
    ("deepseek-chat", "Legacy alias for deepseek-flash"),
    ("deepseek-reasoner", "Legacy alias for deepseek-flash with reasoning"),
)

MODEL_IDS = tuple(entry[0] for entry in MODEL_CATALOG)

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

CHAT_ROLES = ("system", "developer", "user", "assistant", "tool", "function")

# The web chat rejects oversized single inputs ("内容超长，请删减后再试" since the
# November 2026 caps), so prompts are budgeted in characters before they are sent.
DEFAULT_MAX_PROMPT_CHARS = int(os.environ.get("DEEPSEEK_MAX_PROMPT_CHARS", "40000"))
DEFAULT_MAX_TOOL_RESULT_CHARS = int(
    os.environ.get("DEEPSEEK_MAX_TOOL_RESULT_CHARS", "16000")
)
COMPACT_MARKER = "[Earlier context compacted by deepseek-web-gateway]"

# Markers DeepSeek returns as *content* (an HTTP 200 answer) instead of an error.
_UPSTREAM_ERRORS = (
    (
        "auth",
        (
            "invalid_token", "authorization failed", "登录信息已失效",
            "signed out", "signed out of your account", "unauthorized",
            "invalid token",
        ),
    ),
    (
        "context_length",
        (
            "内容超长", "请删减", "content too long", "содержание слишком длинное",
            "prompt is too long", "input is too long",
        ),
    ),
    (
        "conversation_limit",
        (
            "消息数量达到上限", "开启新对话", "length limit reached",
            "start a new chat", "too many messages",
        ),
    ),
    (
        "rate_limit",
        ("请求过于频繁", "rate limit", "too many requests", "usage quota", "请稍后重试"),
    ),
)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #

class ApiError(Exception):
    '''An error that is rendered as an OpenAI error object.'''

    def __init__(self, message, status=400, type="invalid_request_error",
                 param=None, code=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.type = type
        self.param = param
        self.code = code

    def payload(self):
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }


def _require(condition, message, param=None, status=400,
             type="invalid_request_error", code=None):
    if not condition:
        raise ApiError(message, status, type, param, code)


# --------------------------------------------------------------------------- #
# Ids / time
# --------------------------------------------------------------------------- #

def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex}"


def now():
    return int(time.time())


# --------------------------------------------------------------------------- #
# Scalar validation
# --------------------------------------------------------------------------- #

def _optional_number(data, key, low=None, high=None, default=None):
    value = data.get(key)
    if value is None:
        return default
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"'{key}' must be a number.",
        param=key,
    )
    if low is not None:
        _require(value >= low, f"'{key}' must be greater than or equal to {low}.", param=key)
    if high is not None:
        _require(value <= high, f"'{key}' must be less than or equal to {high}.", param=key)
    return float(value)


def _optional_positive_int(data, *keys):
    for key in keys:
        if data.get(key) is not None:
            value = data[key]
            _require(
                isinstance(value, int) and not isinstance(value, bool) and value > 0,
                f"'{key}' must be a positive integer.",
                param=key,
            )
            return value
    return None


def _optional_bool(data, key, default=False):
    value = data.get(key)
    if value is None:
        return default
    _require(isinstance(value, bool), f"'{key}' must be a boolean.", param=key)
    return value


def _stop_sequences(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    _require(
        isinstance(value, list) and all(isinstance(item, str) for item in value),
        "'stop' must be a string or an array of strings.",
        param="stop",
    )
    return list(value)


# --------------------------------------------------------------------------- #
# Content parts
# --------------------------------------------------------------------------- #

_ATTACHMENT_TYPES = frozenset(
    {"image_url", "input_image", "image", "file", "input_file", "document"}
)


def content_to_text(content, attachments=None):
    '''Flatten an OpenAI message `content` into text, collecting attachments.'''
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        raise ApiError(
            "'content' must be a string or an array of content parts.",
            param="messages.content",
        )

    pieces = []
    for part in content:
        if isinstance(part, str):
            pieces.append(part)
            continue
        _require(
            isinstance(part, dict),
            "Each content part must be an object.",
            param="messages.content",
        )
        ptype = str(part.get("type") or "text").lower()
        if ptype in ("text", "input_text", "output_text", "summary_text"):
            text = part.get("text")
            if isinstance(text, str):
                pieces.append(text)
            continue
        if ptype == "refusal":
            text = part.get("refusal")
            if isinstance(text, str):
                pieces.append(text)
            continue
        if ptype in _ATTACHMENT_TYPES:
            if attachments is not None:
                from DeepSeekAPI.attachments import AttachmentError, normalize_part

                try:
                    attachments.append(normalize_part(part))
                except AttachmentError as exc:
                    raise ApiError(str(exc), 400, param="messages.content") from exc
            else:
                name = part.get("filename") or part.get("name") or ptype
                pieces.append(f"[{ptype}: {name}]")
            continue
        # Unknown part types (cache_control, audio, ...) are ignored so that
        # agent clients sending vendor extensions still work.
    return "".join(pieces)


def _is_attachment_part(part):
    return (
        isinstance(part, dict)
        and str(part.get("type") or "").lower() in _ATTACHMENT_TYPES
    )


def split_parts(parts):
    '''Split raw content parts into attachment descriptors and text parts.'''
    from DeepSeekAPI.attachments import normalize_part  # noqa: F401

    attachments = []
    text_parts = []
    for part in parts or []:
        if _is_attachment_part(part):
            attachments.append(normalize_part(part))
        else:
            text_parts.append(part)
    return attachments, text_parts


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #

def normalize_tools(tools, style="chat"):
    '''Validate and flatten tool declarations into `{name, description, parameters}`.'''
    if tools is None:
        return [], {"web_search": False}
    _require(isinstance(tools, list), "'tools' must be an array.", param="tools")

    normalized = []
    meta = {"web_search": False}

    for tool in tools:
        _require(isinstance(tool, dict), "Each tool must be an object.", param="tools")
        ttype = str(tool.get("type") or "function").lower()

        if ttype in ("web_search", "web_search_preview", "web_search_20250305"):
            meta["web_search"] = True
            continue
        if ttype in ("file_search", "code_interpreter", "computer_use", "mcp", "image_generation"):
            # Built-in OpenAI tools have no DeepSeek web equivalent.
            continue

        if ttype == "function":
            spec = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = spec.get("name")
            description = spec.get("description") or ""
            parameters = spec.get("parameters")
            strict = spec.get("strict")
        elif ttype == "custom":
            # Codex sends `{"type":"custom","name":"apply_patch"}`.
            name = tool.get("name")
            description = tool.get("description") or (
                "Free-form custom tool. Put the complete tool input in `input`."
            )
            parameters = {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            }
            strict = None
        else:
            continue

        _require(
            isinstance(name, str) and name.strip(),
            "Each function tool needs a non-empty 'name'.",
            param="tools.name",
        )
        _require(
            parameters is None or isinstance(parameters, dict),
            f"Tool '{name}' has an invalid JSON schema.",
            param="tools.parameters",
        )
        if parameters is None:
            parameters = {"type": "object", "properties": {}}

        if any(existing["name"] == name for existing in normalized):
            continue  # duplicate declarations are ignored

        entry = {
            "name": name,
            "description": description,
            "parameters": parameters,
        }
        if strict is not None:
            entry["strict"] = bool(strict)
        normalized.append(entry)

    return normalized, meta


def normalize_tool_choice(value, tools):
    '''Normalise `tool_choice` into `{"mode": none|auto|required|tool, "name": ...}`.'''
    if value is None:
        return {"mode": "auto" if tools else "none"}
    if isinstance(value, str):
        mode = value.strip().lower()
        _require(
            mode in ("none", "auto", "required"),
            "'tool_choice' must be 'none', 'auto' or 'required'.",
            param="tool_choice",
        )
        _require(
            mode != "required" or bool(tools),
            "'tool_choice' cannot be 'required' without tools.",
            param="tool_choice",
        )
        return {"mode": mode}
    if isinstance(value, dict):
        name = None
        function = value.get("function")
        if isinstance(function, dict):
            name = function.get("name")
        name = name or value.get("name")
        if value.get("type") == "none":
            return {"mode": "none"}
        _require(
            isinstance(name, str) and name.strip(),
            "'tool_choice' objects need a tool name.",
            param="tool_choice",
        )
        _require(
            any(tool["name"] == name for tool in tools),
            f"Unknown tool '{name}' in 'tool_choice'.",
            param="tool_choice",
        )
        return {"mode": "tool", "name": name}
    raise ApiError("'tool_choice' must be a string or an object.", param="tool_choice")


# --------------------------------------------------------------------------- #
# Structured output
# --------------------------------------------------------------------------- #

def normalize_response_format(value, *, responses_style=False):
    '''Validate `response_format` / `text.format`.'''
    if value is None:
        return {"type": "text"}
    _require(isinstance(value, dict), "'response_format' must be an object.",
             param="text.format" if responses_style else "response_format")

    rtype = str(value.get("type") or "text").lower()
    if rtype in ("text", "plain_text"):
        return {"type": "text"}
    if rtype in ("json_object", "json"):
        return {"type": "json_object"}
    _require(
        rtype in ("json_schema", "json_schema_strict"),
        "Unsupported response format type. Use 'text', 'json_object' or 'json_schema'.",
        param="text.format" if responses_style else "response_format",
    )

    spec = value.get("json_schema") if isinstance(value.get("json_schema"), dict) else value
    schema = spec.get("schema")
    _require(isinstance(schema, dict), "'json_schema.schema' must be a JSON schema object.",
             param="text.format" if responses_style else "response_format")
    return {
        "type": "json_schema",
        "name": spec.get("name") or "output",
        "schema": schema,
        "strict": bool(spec.get("strict", True)),
    }


# --------------------------------------------------------------------------- #
# Tool prompt + parsing
# --------------------------------------------------------------------------- #

_TOOL_MANUAL_HEADER = """# Tools

You can run the tools listed below. They are the only way to inspect or change
anything: there is no shell and no other channel.

To call a tool, reply with one fenced block per call and nothing else:

```tool_call
{"name": "<tool_name>", "arguments": {"<parameter>": <value>}}
```

Rules:
- Use only the tool names below, with only their declared parameters and types.
- `arguments` must be valid JSON: no comments, no trailing commas, no ellipses.
- Send several blocks in one reply only when the calls are independent.
- When no tool is needed, answer normally in plain text and call nothing.
- Tool output is supplied by the system as `<tool_result call_id="...">` blocks.
  Never write `<tool_result>`, `User:` or `Assistant:` yourself, and never invent
  output; wait for the real result.
- After a tool result, keep going: call the next tool or give the final answer.

Available tools (JSON Schema):
```json"""


def format_tool_manual(tools, tool_choice=None):
    if not tools:
        return ""
    listing = []
    for tool in tools:
        spec = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = spec.get("name")
        if not name:
            continue
        listing.append(
            {
                "name": name,
                "description": spec.get("description") or "",
                "parameters": spec.get("parameters")
                or {"type": "object", "properties": {}},
            }
        )
    body = json.dumps(listing, ensure_ascii=False, indent=2)
    lines = [_TOOL_MANUAL_HEADER, body, "```"]

    choice = tool_choice or {}
    if choice.get("mode") == "required":
        lines += ["", "You MUST call at least one tool in this reply."]
    elif choice.get("mode") == "tool" and choice.get("name"):
        lines += ["", f"You MUST call exactly the tool `{choice['name']}`."]
    return "\n".join(lines)


def format_output_instruction(response_format):
    if not response_format:
        return ""
    rtype = response_format.get("type")
    if rtype == "json_object":
        return (
            "# Output format\n\nReturn only one JSON object. "
            "No prose and no Markdown fences."
        )
    if rtype == "json_schema":
        schema = json.dumps(response_format.get("schema"), ensure_ascii=False, indent=2)
        return (
            "# Output format\n\nReturn only a JSON value that validates against the "
            "JSON Schema below. No prose and no Markdown fences.\n\n```json\n"
            + schema
            + "\n```"
        )
    return ""


def render_tool_calls(tool_calls):
    '''Render assistant history tool calls in the format the model is taught.'''
    blocks = []
    for call in tool_calls or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        name = function.get("name") or call.get("name")
        if not name:
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {"input": arguments}
        if arguments is None:
            arguments = {}
        blocks.append(
            "```tool_call\n"
            + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
            + "\n```"
        )
    return "\n".join(blocks)


_ANY_FENCE_RE = re.compile(r"```[^\n]*\r?\n(.*?)```", re.S)
_TOOL_FENCE_RE = re.compile(
    r"```[ \t]*(?P<lang>tool_call|tool_calls|tool|function_call|invoke|json|jsonc)?"
    r"[ \t]*\r?\n(?P<body>.*?)```",
    re.S | re.I,
)
_TOOL_FENCE_LANGS = frozenset(
    {"tool_call", "tool_calls", "tool", "function_call", "invoke"}
)
_TOOL_TAG_RE = re.compile(
    r"<(?:tool_call|function_call|invoke)>\s*(.*?)\s*</(?:tool_call|function_call|invoke)>",
    re.S | re.I,
)
_TOOL_CALL_LINE_RE = re.compile(
    r"TOOL_CALL\s*:\s*([A-Za-z0-9_.\-]+)\s*(?:\r?\n+\s*)?arguments\s*:\s*",
    re.I,
)

# DeepSeek's web model is post-trained on its own tool dialect and regularly
# emits that instead of the fenced block it was asked for: either the legacy
# special-token run (`tool_calls_begin … tool_sep …`) or the newer DSML envelope
# (`<｜｜DSML｜｜invoke name="…"><｜｜DSML｜｜parameter …>`). Both are parsed below; markers use
# fullwidth pipes (U+FF5C) and U+2581, so the text is normalised first (1:1
# character mapping, so match offsets still index the original string).
_MARKER_MAP = str.maketrans({"\uff5c": "|", "\u2581": "_"})
_DSML_TAG = r"</?(?:\|{0,2}[^<>|\s]{0,16}\|{0,2})"
_DSML_WRAPPER_RE = re.compile(
    _DSML_TAG + r"\s*(?:tool_calls|function_calls)\b[^>]*>(?P<body>.*?)"
    r"(?:" + _DSML_TAG + r"\s*(?:tool_calls|function_calls)\s*>|$)",
    re.S | re.I,
)
_DSML_INVOKE_RE = re.compile(_DSML_TAG + r"\s*invoke\b(?P<attrs>[^>]*)>", re.I)
_DSML_INVOKE_CLOSE_RE = re.compile(_DSML_TAG + r"\s*invoke\s*>", re.I)
_DSML_PARAM_RE = re.compile(_DSML_TAG + r"\s*parameter\b(?P<attrs>[^>]*)>", re.I)
_DSML_PARAM_CLOSE_RE = re.compile(_DSML_TAG + r"\s*parameter\s*>\s*$", re.I)
_ATTR_NAME_RE = re.compile(r"""name\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I)
_ATTR_STRING_RE = re.compile(r"""string\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I)

_TOKEN_WRAPPER_RE = re.compile(
    r"<\|tool_calls_begin\|>(?P<body>.*?)(?:<\|tool_calls_end\|>|$)", re.S
)
_TOKEN_CALL_RE = re.compile(
    r"<\|tool_call_begin\|>\s*(?P<name>[^<\s]+?)\s*<\|tool_sep\|>"
    r"(?P<args>.*?)(?:<\|tool_call_end\|>|(?=<\|tool_call_begin\|>)|$)",
    re.S,
)

# Markers that are syntax wherever they appear, even when the construct around
# them was cut off mid-stream; they must never reach a client as prose.
_SPECIAL_MARKER_RE = re.compile(
    r"<\|(?:"
    r"begin_of_sentence|end_of_sentence|endoftext|start_of_turn|end_of_turn"
    r"|tool_calls_begin|tool_calls_end|tool_call_begin|tool_call_end"
    r"|tool_sep|tool_calls|tool_call|function_call|invoke|parameter"
    r")\|>",
    re.I,
)

_ROLE_PREFIX_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:Assistant|AI)\s*:(?:[ \t]*\r?\n)?[ \t]*", re.I
)
_TOOL_RESULT_BLOCK_RE = re.compile(r"<tool_result\b[^>]*>.*?</tool_result>", re.S | re.I)


def _match_json(text, start):
    '''Return the index just past a balanced JSON value, or None.'''
    stack = []
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if not stack or stack.pop() != char:
                return None
            if not stack:
                return index + 1
    return None


def _iter_json_blobs(text, start=0):
    index = start
    length = len(text)
    while index < length:
        char = text[index]
        if char in "{[":
            end = _match_json(text, index)
            if end is not None:
                blob = text[index:end]
                try:
                    yield index, end, json.loads(blob)
                except ValueError:
                    index += 1
                    continue
                index = end
                continue
        index += 1


def _calls_from_value(value):
    '''Extract `(name, arguments)` pairs from one decoded JSON value.'''
    found = []
    if isinstance(value, list):
        for item in value:
            found.extend(_calls_from_value(item))
        return found
    if not isinstance(value, dict):
        return found

    for key in ("tool_calls", "tool_call", "function_call", "calls"):
        if key in value:
            inner = _calls_from_value(value[key])
            if inner:
                return inner

    function = value.get("function")
    name = value.get("name") or value.get("tool") or value.get("tool_name")
    if not name and isinstance(function, dict):
        name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        return found

    arguments = value.get("arguments")
    if arguments is None and isinstance(function, dict):
        arguments = function.get("arguments")
    if arguments is None:
        arguments = value.get("parameters") or value.get("args") or {}
    if isinstance(arguments, str):
        try:
            json.loads(arguments)
        except ValueError:
            arguments = {"input": arguments}
    elif not isinstance(arguments, (dict, list)):
        arguments = {"input": arguments}
    found.append((name.strip(), arguments))
    return found


def _looks_like_tool_payload(value):
    if isinstance(value, list):
        return any(_looks_like_tool_payload(item) for item in value)
    if not isinstance(value, dict):
        return False
    if any(key in value for key in ("tool_calls", "tool_call", "function_call")):
        return True
    return "name" in value and any(
        key in value for key in ("arguments", "parameters", "args")
    )


def clean_assistant_text(text):
    '''Drop transcript artefacts a model occasionally imitates.

    The model sometimes continues the rendered transcript (``Assistant:``) or
    writes fake ``<tool_result>`` blocks; neither belongs in an answer.
    '''
    if not text:
        return text
    cleaned = _ROLE_PREFIX_RE.sub("", text)
    cleaned = _TOOL_RESULT_BLOCK_RE.sub("", cleaned)
    return cleaned.strip()


def _attr(regex, attrs):
    match = regex.search(attrs or "")
    if not match:
        return None
    return match.group(1) if match.group(1) is not None else match.group(2)


def _parse_dsml_block(body, base=0):
    '''Turn one DSML body into `(name, arguments, span)` triples.'''
    calls = []
    starts = [match.start() for match in _DSML_INVOKE_RE.finditer(body)]
    starts.append(len(body))
    for index in range(len(starts) - 1):
        start, end = starts[index], starts[index + 1]
        match = _DSML_INVOKE_RE.match(body, start)
        if match is None:
            continue
        name = _attr(_ATTR_NAME_RE, match.group("attrs"))
        if not name:
            continue
        inner = body[match.end():end]
        params = {}
        param_starts = [pm.start() for pm in _DSML_PARAM_RE.finditer(inner)]
        param_starts.append(len(inner))
        for position in range(len(param_starts) - 1):
            p_start, p_end = param_starts[position], param_starts[position + 1]
            param = _DSML_PARAM_RE.match(inner, p_start)
            if param is None:
                continue
            key = _attr(_ATTR_NAME_RE, param.group("attrs"))
            if not key:
                continue
            value = _DSML_PARAM_CLOSE_RE.sub("", inner[param.end():p_end]).strip()
            as_string = (_attr(_ATTR_STRING_RE, param.group("attrs")) or "true").lower()
            if as_string == "false":
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            params[key] = value
        # The span ends at the closing invoke tag when there is one, so removing
        # the call never swallows the prose that follows it.
        close = _DSML_INVOKE_CLOSE_RE.search(body, match.end(), end)
        span_end = close.end() if close else match.end()
        calls.append((name.strip(), params, (base + start, base + span_end)))
    return calls


def _parse_native_block(body, base=0):
    '''Turn a legacy `tool_call_begin … tool_sep …` body into call triples.'''
    calls = []
    for match in _TOKEN_CALL_RE.finditer(body):
        name = match.group("name").strip()
        if "." in name:
            name = name.rsplit(".", 1)[-1]
        raw = match.group("args").strip()
        try:
            arguments = json.loads(raw) if raw else {}
        except ValueError:
            arguments = {"input": raw}
        if not isinstance(arguments, (dict, list)):
            arguments = {"input": arguments}
        start, end = match.span()
        if body.startswith("<|tool_call_end|>", end):
            end += len("<|tool_call_end|>")
        calls.append((name, arguments, (base + start, base + end)))
    return calls


def _covered(start, end, spans):
    return any(span_start <= start and end <= span_end for span_start, span_end in spans)


def extract_tool_calls(text, allowed_names):
    '''Parse tool calls out of a model answer.

    Returns `(content_without_calls, calls)`, where each call is an OpenAI
    `tool_calls` entry. Calls to tools that were not declared are dropped, and
    the syntax that carried them is removed from the answer either way, so a
    client never receives DeepSeek's markers as text. Accepted dialects: the
    fenced block the prompt teaches, `<tool_call>` tags, bare JSON envelopes,
    DeepSeek DSML invoke/parameter blocks and the legacy special-token run.
    '''
    if not text:
        return "", []
    allowed = {name for name in (allowed_names or []) if name}
    if not allowed:
        return clean_assistant_text(text), []

    normal = text.translate(_MARKER_MAP)
    calls = []
    removed = []

    def keep(pairs):
        for name, arguments in pairs:
            if name not in allowed:
                continue
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False)
                        if not isinstance(arguments, str)
                        else arguments,
                    },
                }
            )

    def pairs_from_json(blob):
        try:
            values = [json.loads(blob)]
        except ValueError:
            values = [value for _start, _end, value in _iter_json_blobs(blob)]
        pairs = []
        for value in values:
            if _looks_like_tool_payload(value):
                pairs.extend(_calls_from_value(value))
        return pairs

    for match in _TOOL_FENCE_RE.finditer(normal):
        body = match.group("body").strip()
        if not body:
            continue
        lang = (match.group("lang") or "").lower()
        pairs = pairs_from_json(body)
        if not pairs and lang not in _TOOL_FENCE_LANGS:
            continue  # a plain code fence is left alone
        removed.append(match.span())
        keep(pairs)

    for match in _TOOL_TAG_RE.finditer(normal):
        removed.append(match.span())
        keep(pairs_from_json(match.group(1).strip()))

    wrapped_dsml = False
    for match in _DSML_WRAPPER_RE.finditer(normal):
        wrapped_dsml = True
        removed.append(match.span())
        keep(
            (name, arguments)
            for name, arguments, _span in _parse_dsml_block(match.group("body"))
        )

    wrapped_native = False
    for match in _TOKEN_WRAPPER_RE.finditer(normal):
        wrapped_native = True
        removed.append(match.span())
        keep(
            (name, arguments)
            for name, arguments, _span in _parse_native_block(match.group("body"))
        )

    # Unwrapped dialects (a bare invoke, a bare special-token run).
    if not wrapped_dsml and _DSML_INVOKE_RE.search(normal):
        for name, arguments, span in _parse_dsml_block(normal):
            removed.append(span)
            keep([(name, arguments)])

    if not wrapped_native:
        for name, arguments, span in _parse_native_block(normal):
            removed.append(span)
            keep([(name, arguments)])

    # Bare envelopes such as {"tool_call": {...}} are accepted when they carry
    # an explicit tool envelope; bare argument objects in prose are not.
    for start, end, value in _iter_json_blobs(normal):
        if _covered(start, end, removed):
            continue
        if isinstance(value, dict) and any(
            key in value for key in ("tool_calls", "tool_call", "function_call")
        ):
            removed.append((start, end))
            keep(_calls_from_value(value))

    # `TOOL_CALL: name` followed by an `arguments: {...}` line.
    for match in _TOOL_CALL_LINE_RE.finditer(normal):
        if _covered(match.start(), match.end(), removed):
            continue
        blob_start = match.end()
        for start, end, value in _iter_json_blobs(normal, blob_start):
            if start - blob_start > 8:
                continue
            arguments = value if isinstance(value, dict) else {"input": value}
            removed.append((match.start(), end))
            keep([(match.group(1), arguments)])
            break

    # A marker that survived (an unterminated construct, say) is still syntax.
    for match in _SPECIAL_MARKER_RE.finditer(normal):
        if not _covered(match.start(), match.end(), removed):
            removed.append(match.span())

    if not removed:
        return clean_assistant_text(text), []

    # Remove the matched spans from the original text, keeping surrounding prose.
    remaining = []
    cursor = 0
    for start, end in sorted(set(removed)):
        if start < cursor:
            continue
        remaining.append(text[cursor:start])
        cursor = end
    remaining.append(text[cursor:])
    content = re.sub(r"\n{3,}", "\n\n", "".join(remaining)).strip()
    return clean_assistant_text(content), calls


# --------------------------------------------------------------------------- #
# Structured output post-processing
# --------------------------------------------------------------------------- #

def _extract_json_value(text):
    stripped = (text or "").strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        pass

    for match in _ANY_FENCE_RE.finditer(stripped):
        body = match.group(1).strip()
        try:
            return json.loads(body)
        except ValueError:
            continue

    for _start, _end, value in _iter_json_blobs(stripped):
        return value
    return None


def apply_response_format(text, response_format):
    '''Coerce the answer into the requested JSON shape when possible.'''
    if not response_format or response_format.get("type") == "text":
        return text
    value = _extract_json_value(text)
    if value is None:
        return text
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return text


# --------------------------------------------------------------------------- #
# Prompt assembly
# --------------------------------------------------------------------------- #

def collect_attachments(messages):
    '''Pull attachment descriptors out of a message list (no I/O).'''
    from DeepSeekAPI.attachments import AttachmentError, normalize_part

    found = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, (list, tuple)):
            continue
        for part in content:
            if _is_attachment_part(part):
                try:
                    found.append(normalize_part(part))
                except AttachmentError as exc:
                    raise ApiError(str(exc), 400, param="messages.content") from exc
    return found


def build_prompt(messages, instructions=None, tools=None, tool_choice=None,
                 response_format=None, transcript=True, context_text=None,
                 max_chars=None):
    '''Render messages into one DeepSeek prompt plus collected attachments.

    `transcript=False` is used when a remote chat session is reused: only the
    messages after the last assistant turn are sent, because the session
    already holds the earlier conversation.
    '''
    attachments = []
    system_parts = []
    conversation = []

    if isinstance(instructions, str) and instructions.strip():
        system_parts.append(instructions.strip())

    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user").lower()
        if role == "developer":
            role = "system"
        if role == "system":
            text = content_to_text(message.get("content"))
            if text.strip():
                system_parts.append(text.strip())
            continue
        conversation.append((role, message))

    manual = format_tool_manual(tools, tool_choice)
    if manual:
        system_parts.append(manual)
    format_block = format_output_instruction(response_format)
    if format_block:
        system_parts.append(format_block)
    if isinstance(context_text, str) and context_text.strip():
        system_parts.append(context_text.strip())

    selected = conversation
    if not transcript:
        last_assistant = -1
        for index, (role, _message) in enumerate(conversation):
            if role == "assistant":
                last_assistant = index
        selected = conversation[last_assistant + 1:] or conversation[-1:]

    rendered = []
    for role, message in selected:
        text = content_to_text(message.get("content"), attachments)
        if role == "user":
            rendered.append(("User", text))
        elif role == "assistant":
            calls = render_tool_calls(message.get("tool_calls") or [])
            body = "\n\n".join(part for part in (text.strip(), calls) if part)
            rendered.append(("Assistant", body))
        elif role in ("tool", "function"):
            label = message.get("tool_call_id") or message.get("name") or "tool"
            rendered.append(
                ("Tool", f'<tool_result call_id="{label}">\n{text.strip()}\n</tool_result>')
            )
        else:
            rendered.append(("User", text))

    if len(rendered) == 1 and rendered[0][0] == "User" and not system_parts:
        blocks = [("turn", rendered[0][1].strip())]
    else:
        blocks = [("system", block.strip()) for block in system_parts if block.strip()]
        for label, body in rendered:
            if not body.strip():
                continue
            if label == "Tool":
                blocks.append(("tool", body.strip()))
            else:
                blocks.append(("turn", f"{label}:\n{body.strip()}"))

    budget = int(max_chars or DEFAULT_MAX_PROMPT_CHARS)
    blocks, truncated = _fit_blocks(blocks, budget)
    prompt = "\n\n".join(text for _kind, text in blocks if text.strip())
    if len(prompt) > budget:
        prompt = _shrink(prompt, budget, "prompt")[0]

    return {
        "prompt": prompt,
        "attachments": attachments,
        "truncated": truncated,
        "chars": len(prompt),
    }


# --------------------------------------------------------------------------- #
# Chat Completions parsing
# --------------------------------------------------------------------------- #

_IGNORED_CHAT_PARAMS = (
    "temperature", "top_p", "presence_penalty", "frequency_penalty", "seed",
    "logprobs", "top_logprobs", "logit_bias", "parallel_tool_calls",
    "service_tier", "store", "metadata", "modalities", "audio", "prediction",
    "prompt_cache_key", "prompt_cache_retention", "safety_identifier",
    "verbosity", "include_obfuscation", "web_search_options",
)


def parse_reasoning(data):
    '''Resolve thinking / reasoning effort from a request body.'''
    effort = data.get("reasoning_effort")
    reasoning = data.get("reasoning")
    if effort is None and isinstance(reasoning, dict):
        effort = reasoning.get("effort")
    elif effort is None and isinstance(reasoning, str):
        effort = reasoning

    if effort is not None:
        _require(
            isinstance(effort, str) and effort.strip().lower() in REASONING_EFFORTS,
            f"'reasoning_effort' must be one of {', '.join(REASONING_EFFORTS)}.",
            param="reasoning_effort",
        )
        effort = effort.strip().lower()

    thinking = data.get("thinking_enabled")
    thinking_value = data.get("thinking")
    if isinstance(thinking_value, dict):
        mode = str(thinking_value.get("type") or "").lower()
        if mode in ("enabled", "on", "true"):
            thinking = True
        elif mode in ("disabled", "off", "false"):
            thinking = False
    elif isinstance(thinking_value, bool):
        thinking = thinking_value
    if thinking is not None:
        _require(isinstance(thinking, bool), "'thinking_enabled' must be a boolean.",
                 param="thinking_enabled")

    if thinking is None and effort is None:
        return None, None
    if thinking is False:
        return False, None
    if effort == "none":
        return False, None
    return True, effort


def parse_chat_request(data):
    '''Validate a Chat Completions body.'''
    _require(isinstance(data, dict), "Request body must be a JSON object.")

    messages = data.get("messages")
    _require(
        isinstance(messages, list) and bool(messages),
        "'messages' must be a non-empty array.",
        param="messages",
    )
    for index, message in enumerate(messages):
        _require(isinstance(message, dict),
                 f"'messages[{index}]' must be an object.", param=f"messages[{index}]")
        role = str(message.get("role") or "").lower()
        _require(
            role in CHAT_ROLES,
            f"'messages[{index}].role' must be one of {', '.join(CHAT_ROLES)}.",
            param=f"messages[{index}].role",
        )
        if role == "tool":
            _require(
                message.get("tool_call_id"),
                f"'messages[{index}]' is a tool message and needs 'tool_call_id'.",
                param=f"messages[{index}].tool_call_id",
            )

    model = data.get("model") or DEFAULT_MODEL
    _require(isinstance(model, str) and model.strip(), "'model' must be a string.",
             param="model")

    n = _optional_positive_int(data, "n")
    _require(n in (None, 1), "Only n=1 is supported by DeepSeek.", param="n")

    stream = _optional_bool(data, "stream", False)
    stream_options = data.get("stream_options") or {}
    _require(isinstance(stream_options, dict), "'stream_options' must be an object.",
             param="stream_options")
    include_usage = bool(stream_options.get("include_usage"))

    # Legacy `functions` / `function_call` are accepted as aliases.
    raw_tools = data.get("tools")
    if raw_tools is None and isinstance(data.get("functions"), list):
        raw_tools = [
            {"type": "function", "function": item}
            for item in data["functions"]
            if isinstance(item, dict)
        ]
    tools, tool_meta = normalize_tools(raw_tools)

    raw_choice = data.get("tool_choice")
    if raw_choice is None:
        legacy_choice = data.get("function_call")
        if legacy_choice == "auto":
            raw_choice = "auto"
        elif legacy_choice in ("none", None):
            raw_choice = None
        elif isinstance(legacy_choice, dict) and legacy_choice.get("name"):
            raw_choice = {"type": "function", "function": {"name": legacy_choice["name"]}}

    tool_choice = normalize_tool_choice(raw_choice, tools)
    if tool_choice.get("mode") == "none":
        tools = []

    thinking, effort = parse_reasoning(data)

    search = bool(data.get("search_enabled")) or tool_meta["web_search"]

    session_key = data.get("session_id")
    _require(
        session_key is None or isinstance(session_key, str),
        "'session_id' must be a string.",
        param="session_id",
    )

    user = data.get("user")
    _require(user is None or isinstance(user, str), "'user' must be a string.", param="user")

    return {
        "kind": "chat",
        "model": model.strip(),
        "messages": messages,
        "stream": stream,
        "include_usage": include_usage,
        "tools": tools,
        "tool_choice": tool_choice,
        "response_format": normalize_response_format(data.get("response_format")),
        "thinking": thinking,
        "reasoning_effort": effort,
        "search": search,
        "max_tokens": _optional_positive_int(data, "max_completion_tokens", "max_tokens"),
        "stop": _stop_sequences(data.get("stop")),
        "temperature": _optional_number(data, "temperature", 0, 2, 1.0),
        "top_p": _optional_number(data, "top_p", 0, 1, 1.0),
        "session_key": session_key,
        "user": user,
        "metadata": data.get("metadata") if isinstance(data.get("metadata"), dict) else {},
        "store": bool(data.get("store", False)),
        "ignored": [key for key in _IGNORED_CHAT_PARAMS if key in data],
    }


def parse_completion_request(data):
    '''Validate a legacy `/v1/completions` body.'''
    _require(isinstance(data, dict), "Request body must be a JSON object.")
    prompt = data.get("prompt")
    if isinstance(prompt, list):
        _require(
            all(isinstance(item, str) for item in prompt),
            "'prompt' arrays must contain strings.",
            param="prompt",
        )
        prompt = "\n".join(prompt)
    _require(
        isinstance(prompt, str) and bool(prompt.strip()),
        "'prompt' must be a non-empty string.",
        param="prompt",
    )
    model = data.get("model") or DEFAULT_MODEL
    _require(isinstance(model, str) and model.strip(), "'model' must be a string.",
             param="model")
    return {
        "kind": "completion",
        "model": model.strip(),
        "messages": [{"role": "user", "content": prompt}],
        "prompt": prompt,
        "echo": bool(data.get("echo", False)),
        "stream": _optional_bool(data, "stream", False),
        "include_usage": bool((data.get("stream_options") or {}).get("include_usage")),
        "tools": [],
        "tools_raw": [],
        "tool_choice": {"mode": "none"},
        "response_format": {"type": "text"},
        "thinking": None,
        "reasoning_effort": None,
        "search": bool(data.get("search_enabled")),
        "max_tokens": _optional_positive_int(data, "max_tokens"),
        "stop": _stop_sequences(data.get("stop")),
        "temperature": _optional_number(data, "temperature", 0, 2, 1.0),
        "top_p": _optional_number(data, "top_p", 0, 1, 1.0),
        "session_key": data.get("session_id"),
        "user": data.get("user"),
        "metadata": {},
        "store": False,
        "ignored": [],
    }


# --------------------------------------------------------------------------- #
# Responses API parsing
# --------------------------------------------------------------------------- #

def responses_input_to_messages(input_value):
    '''Convert a Responses `input` value into Chat-Completions messages.'''
    if input_value is None:
        return []
    if isinstance(input_value, str):
        return [{"role": "user", "content": input_value}]
    _require(
        isinstance(input_value, list),
        "'input' must be a string or an array of input items.",
        param="input",
    )

    messages = []
    for index, item in enumerate(input_value):
        _require(isinstance(item, dict), f"'input[{index}]' must be an object.",
                 param=f"input[{index}]")
        item_type = item.get("type")
        if item_type is None:
            item_type = "message" if item.get("role") else None

        if item_type == "message":
            role = str(item.get("role") or "user").lower()
            _require(
                role in ("user", "assistant", "system", "developer"),
                f"'input[{index}].role' must be user, assistant, system or developer.",
                param=f"input[{index}].role",
            )
            messages.append({"role": role, "content": item.get("content") or ""})
            continue

        if item_type in ("function_call", "custom_tool_call"):
            call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:24]}"
            name = item.get("name")
            _require(isinstance(name, str) and name, f"'input[{index}]' needs a tool name.",
                     param=f"input[{index}].name")
            if item_type == "custom_tool_call":
                arguments = json.dumps({"input": item.get("input") or ""})
            else:
                arguments = item.get("arguments") or "{}"
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
            call = {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            if (
                messages
                and messages[-1].get("role") == "assistant"
                and messages[-1].get("tool_calls")
                and not messages[-1].get("content")
            ):
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
            continue

        if item_type in ("function_call_output", "custom_tool_call_output"):
            call_id = item.get("call_id")
            _require(call_id, f"'input[{index}]' needs 'call_id'.",
                     param=f"input[{index}].call_id")
            output = item.get("output")
            text = content_to_text(output) if isinstance(output, list) else (
                output if isinstance(output, str) else json.dumps(output)
            )
            messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
            continue

        # reasoning, item_reference, web_search_call and other items carry no
        # new instruction for the text interface and are skipped.
    return messages


def messages_from_output_items(output):
    '''Turn previous Responses output items back into chat messages.'''
    messages = []
    for item in output or []:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "message":
            text = "".join(
                part.get("text") or ""
                for part in item.get("content") or []
                if isinstance(part, dict) and part.get("type") in ("output_text", "text")
            )
            if text:
                messages.append({"role": "assistant", "content": text})
        elif item_type == "function_call":
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": item.get("call_id") or item.get("id"),
                            "type": "function",
                            "function": {
                                "name": item.get("name"),
                                "arguments": item.get("arguments") or "{}",
                            },
                        }
                    ],
                }
            )
    return messages


def parse_responses_request(data):
    '''Validate a Responses API body.'''
    _require(isinstance(data, dict), "Request body must be a JSON object.")

    model = data.get("model") or DEFAULT_MODEL
    _require(isinstance(model, str) and model.strip(), "'model' must be a string.",
             param="model")

    instructions = data.get("instructions")
    _require(instructions is None or isinstance(instructions, str),
             "'instructions' must be a string.", param="instructions")

    input_value = data.get("input")
    _require(
        input_value is not None or (isinstance(instructions, str) and instructions.strip()),
        "At least one of 'input' and 'instructions' is required.",
        param="input",
    )
    messages = responses_input_to_messages(input_value)

    tools, tool_meta = normalize_tools(data.get("tools"), style="responses")
    tool_choice = normalize_tool_choice(data.get("tool_choice"), tools)
    if tool_choice.get("mode") == "none":
        tools = []

    thinking, effort = parse_reasoning(data)

    text_config = data.get("text")
    _require(text_config is None or isinstance(text_config, dict),
             "'text' must be an object.", param="text")
    response_format = normalize_response_format(
        (text_config or {}).get("format"), responses_style=True
    )

    previous = data.get("previous_response_id")
    _require(previous is None or isinstance(previous, str),
             "'previous_response_id' must be a string.", param="previous_response_id")

    return {
        "kind": "responses",
        "model": model.strip(),
        "messages": messages,
        "instructions": instructions,
        "input": input_value,
        "stream": _optional_bool(data, "stream", False),
        "include_usage": True,
        "tools": tools,
        "tools_raw": data.get("tools") or [],
        "tool_choice": tool_choice,
        "tool_choice_raw": data.get("tool_choice") if isinstance(data.get("tool_choice"), str) else (
            "auto" if tools else "none"
        ),
        "response_format": response_format,
        "text_format_raw": (text_config or {}).get("format") or {"type": "text"},
        "thinking": thinking,
        "reasoning_effort": effort,
        "search": bool(data.get("search_enabled")) or tool_meta["web_search"],
        "max_tokens": _optional_positive_int(data, "max_output_tokens"),
        "stop": [],
        "temperature": _optional_number(data, "temperature", 0, 2, 1.0),
        "top_p": _optional_number(data, "top_p", 0, 1, 1.0),
        "session_key": data.get("session_id"),
        "user": data.get("user"),
        "metadata": data.get("metadata") if isinstance(data.get("metadata"), dict) else {},
        "store": False,
        "previous_response_id": previous,
        "parallel_tool_calls": _optional_bool(data, "parallel_tool_calls", True),
        "include": data.get("include") if isinstance(data.get("include"), list) else [],
        "reasoning_summary": (
            data["reasoning"].get("summary")
            if isinstance(data.get("reasoning"), dict)
            else None
        ),
        "ignored": [
            key for key in ("truncation", "include", "background", "max_tool_calls",
                            "service_tier", "prompt", "conversation", "store")
            if key in data
        ],
    }


# --------------------------------------------------------------------------- #
# Anthropic Messages parsing
# --------------------------------------------------------------------------- #

def _anthropic_block_text(value):
    '''Flatten an Anthropic tool_result/image content value into text.'''
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in (None, "text"):
                    parts.append(block.get("text") or "")
                elif block.get("type") == "image":
                    parts.append("[image omitted]")
        return "".join(parts)
    if isinstance(value, dict):
        return _anthropic_block_text(value.get("content"))
    return "" if value is None else str(value)


def _anthropic_system_text(system):
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for block in system:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text") or "")
        return "\n\n".join(part for part in parts if part)
    return None


def parse_anthropic_request(data):
    '''Validate an Anthropic Messages body.'''
    _require(isinstance(data, dict), "Request body must be a JSON object.")
    raw_messages = data.get("messages")
    _require(
        isinstance(raw_messages, list) and bool(raw_messages),
        "'messages' must be a non-empty array.",
        param="messages",
    )

    messages = []
    for index, message in enumerate(raw_messages):
        _require(isinstance(message, dict), f"'messages[{index}]' must be an object.",
                 param=f"messages[{index}]")
        role = str(message.get("role") or "user").lower()
        _require(role in ("user", "assistant"), f"'messages[{index}].role' must be "
                 "user or assistant.", param=f"messages[{index}].role")
        content = message.get("content")
        if not isinstance(content, list):
            messages.append({"role": role, "content": content})
            continue

        # Claude Code sends tool_use blocks in assistant turns and tool_result
        # blocks in user turns; both must survive the trip to a text prompt.
        text_parts = []
        tool_calls = []
        tool_results = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type in (None, "text"):
                text_parts.append(block.get("text") or "")
            elif block_type == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {
                            "name": block.get("name") or "",
                            "arguments": json.dumps(
                                block.get("input") or {}, ensure_ascii=False
                            ),
                        },
                    }
                )
            elif block_type == "tool_result":
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id") or "",
                        "content": _anthropic_block_text(block.get("content")),
                    }
                )
            # thinking / redacted_thinking / server tool blocks add nothing the
            # text interface can reuse.

        text = "".join(text_parts)
        if role == "assistant":
            entry = {"role": "assistant", "content": text or None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)
        else:
            messages.extend(tool_results)
            if text or not tool_results:
                messages.append({"role": "user", "content": text})

    tools = []
    for tool in data.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        if str(tool.get("type") or "").startswith("web_search"):
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue
        tools.append(
            {
                "name": name,
                "description": tool.get("description") or "",
                "parameters": tool.get("input_schema")
                or {"type": "object", "properties": {}},
            }
        )

    choice = data.get("tool_choice")
    if isinstance(choice, dict):
        choice_type = choice.get("type")
        if choice_type == "none":
            tool_choice = {"mode": "none"}
            tools = []
        elif choice_type == "any":
            tool_choice = {"mode": "required"}
        elif choice_type == "tool":
            tool_choice = {"mode": "tool", "name": choice.get("name")}
        else:
            tool_choice = {"mode": "auto" if tools else "none"}
    else:
        tool_choice = {"mode": "auto" if tools else "none"}

    thinking = data.get("thinking")
    thinking_enabled = None
    if isinstance(thinking, dict):
        thinking_enabled = str(thinking.get("type") or "").lower() == "enabled"

    model = data.get("model") or DEFAULT_MODEL
    _require(isinstance(model, str) and model.strip(), "'model' must be a string.",
             param="model")

    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}

    return {
        "kind": "anthropic",
        "model": model.strip(),
        "messages": messages,
        "instructions": _anthropic_system_text(data.get("system")),
        "stream": _optional_bool(data, "stream", False),
        "include_usage": True,
        "tools": tools,
        "tool_choice": tool_choice,
        "response_format": {"type": "text"},
        "thinking": thinking_enabled,
        "reasoning_effort": None,
        "search": False,
        "max_tokens": _optional_positive_int(data, "max_tokens"),
        "stop": _stop_sequences(data.get("stop_sequences")),
        "temperature": _optional_number(data, "temperature", 0, 1, 1.0),
        "top_p": _optional_number(data, "top_p", 0, 1, 1.0),
        "session_key": data.get("session_id"),
        "user": metadata.get("user_id"),
        "metadata": metadata,
        "store": False,
        "ignored": ["top_k"],
    }


# --------------------------------------------------------------------------- #
# Usage
# --------------------------------------------------------------------------- #

def estimate_tokens(text):
    '''Rough token estimate (DeepSeek Web reports no prompt usage).'''
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def build_usage(prompt, completion, reasoning=None, upstream_completion_tokens=None):
    '''Estimate token usage, preferring DeepSeek's reported completion count.'''
    prompt_tokens = estimate_tokens(prompt)
    reasoning_tokens = estimate_tokens(reasoning)
    completion_tokens = upstream_completion_tokens
    if not isinstance(completion_tokens, int) or completion_tokens <= 0:
        completion_tokens = estimate_tokens(completion) + reasoning_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }


def responses_usage(usage):
    return {
        "input_tokens": usage.get("prompt_tokens", 0),
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": usage.get("completion_tokens", 0),
        "output_tokens_details": {
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens", 0
            )
        },
        "total_tokens": usage.get("total_tokens", 0),
    }


# --------------------------------------------------------------------------- #
# Chat Completions objects
# --------------------------------------------------------------------------- #

def chat_completion(completion_id, model, created, text="", thought=None,
                    tool_calls=None, usage=None, finish_reason="stop"):
    if tool_calls:
        content = text or None
    else:
        content = text or ""
    message = {"role": "assistant", "content": content}
    if thought:
        message["reasoning_content"] = thought
    if tool_calls:
        message["tool_calls"] = tool_calls

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
        "system_fingerprint": "deepseek-web",
    }


def chat_chunk(completion_id, model, created, delta, finish_reason=None, usage=None):
    chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "system_fingerprint": "deepseek-web",
        "choices": [
            {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def tool_call_deltas(tool_calls, start_index=0):
    '''Render parsed tool calls as streaming `tool_calls` deltas.'''
    deltas = []
    for offset, call in enumerate(tool_calls or []):
        index = start_index + offset
        deltas.append(
            {
                "tool_calls": [
                    {
                        "index": index,
                        "id": call.get("id"),
                        "type": "function",
                        "function": {
                            "name": call["function"]["name"],
                            "arguments": call["function"]["arguments"],
                        },
                    }
                ]
            }
        )
    return deltas


def text_network_objects(completion_id, model, created, text, usage=None,
                         finish_reason="stop", echo_text=""):
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "text": (echo_text or "") + (text or ""),
                "index": 0,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


# --------------------------------------------------------------------------- #
# Responses objects
# --------------------------------------------------------------------------- #

def response_message_item(item_id, text):
    return {
        "id": item_id,
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [
            {
                "type": "output_text",
                "text": text,
                "annotations": [],
                "logprobs": [],
            }
        ],
    }


def response_reasoning_item(item_id, text, encrypted_content=None, summary=None):
    item = {
        "id": item_id,
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": summary}] if summary else [],
        "content": [{"type": "reasoning_text", "text": text}] if text else [],
    }
    if encrypted_content:
        item["encrypted_content"] = encrypted_content
    return item


def response_function_call_item(item_id, call_id, name, arguments):
    return {
        "id": item_id,
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def response_object(response_id, model, created_at, status="completed", output=None,
                    usage=None, instructions=None, max_output_tokens=None,
                    temperature=1.0, top_p=1.0, tool_choice="auto", tools=None,
                    text_format=None, previous_response_id=None, metadata=None,
                    user=None, reasoning_effort=None, parallel_tool_calls=True,
                    error=None, incomplete_details=None):
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": instructions,
        "max_output_tokens": max_output_tokens,
        "model": model,
        "output": output or [],
        "parallel_tool_calls": bool(parallel_tool_calls),
        "previous_response_id": previous_response_id,
        "reasoning": {"effort": reasoning_effort, "summary": None},
        "store": False,
        "temperature": temperature,
        "text": {"format": text_format or {"type": "text"}},
        "tool_choice": tool_choice,
        "tools": tools or [],
        "top_p": top_p,
        "truncation": "disabled",
        "usage": usage,
        "user": user,
        "metadata": metadata or {},
    }


def output_items_to_output(tool_calls_with_ids):
    '''Helper converting stored responses output back to OpenAI tool_calls.'''
    calls = []
    for item in tool_calls_with_ids or []:
        if item.get("type") == "function_call":
            calls.append(
                {
                    "id": item.get("call_id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name"),
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )
    return calls


# --------------------------------------------------------------------------- #
# Anthropic objects
# --------------------------------------------------------------------------- #

def anthropic_message(message_id, model, text=None, thought=None, tool_calls=None,
                      stop_reason="end_turn", usage=None):
    content = []
    if thought:
        content.append(
            {
                "type": "thinking",
                "thinking": thought,
                "signature": thinking_signature(thought),
            }
        )
    if text:
        content.append({"type": "text", "text": text})
    for call in tool_calls or []:
        try:
            arguments = json.loads(call["function"]["arguments"])
        except (ValueError, KeyError, TypeError):
            arguments = {"input": (call.get("function") or {}).get("arguments")}
        content.append(
            {
                "type": "tool_use",
                "id": call.get("id"),
                "name": call["function"]["name"],
                "input": arguments,
            }
        )

    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": (usage or {}).get("prompt_tokens", 0),
            "output_tokens": (usage or {}).get("completion_tokens", 0),
        },
    }


# --------------------------------------------------------------------------- #
# Prompt budgeting
# --------------------------------------------------------------------------- #

def _shrink(text, limit, label="content"):
    '''Keep the head and tail of an oversized block, marking what was cut.'''
    if limit <= 0 or len(text) <= limit:
        return text, False
    reserved = len(f"\n… [{label}: 0000000000 characters omitted] …\n")
    if limit <= reserved + 20:
        return text[:limit], True
    room = limit - reserved
    head = max(1, int(room * 0.65))
    tail = max(0, room - head)
    omitted = len(text) - head - tail
    marker = f"\n… [{label}: {omitted} characters omitted] …\n"
    return text[:head] + marker + (text[-tail:] if tail else ""), True


def _fit_blocks(blocks, budget):
    '''Bound the prompt below DeepSeek's single-input character cap.

    Long tool output is shortened first, then the middle of the conversation is
    replaced by a marker while the system prompt, the first turn and the newest
    turns are kept. This is what keeps an agent loop alive instead of getting
    "内容超长，请删减后再试" back as an answer.
    '''
    budget = max(2000, int(budget))
    turn_limit = max(DEFAULT_MAX_TOOL_RESULT_CHARS, budget // 2)
    fitted = []
    truncated = False
    for kind, text in blocks:
        limit = DEFAULT_MAX_TOOL_RESULT_CHARS if kind == "tool" else turn_limit
        label = "tool output" if kind == "tool" else "message"
        shrunk, was_cut = _shrink(text, limit, label)
        fitted.append((kind, shrunk))
        truncated = truncated or was_cut

    def size(items):
        return sum(len(text) + 2 for _kind, text in items)

    if size(fitted) <= budget:
        return fitted, truncated

    system = [item for item in fitted if item[0] == "system"]
    turns = [item for item in fitted if item[0] != "system"]
    if not turns:
        return [("system", _shrink("\n\n".join(t for _k, t in system), budget, "prompt")[0])], True

    keep_first = turns[:1]
    used = size(system + keep_first) + len(COMPACT_MARKER) + 2
    tail = []
    for block in reversed(turns[1:]):
        cost = len(block[1]) + 2
        if used + cost > budget:
            break
        tail.insert(0, block)
        used += cost
    if not tail and turns[1:]:
        # Nothing fits whole: keep the newest turn, shortened to the remainder.
        newest = turns[-1]
        room = max(500, budget - used)
        shrunk, _cut = _shrink(newest[1], room, "message")
        tail = [(newest[0], shrunk)]
    compacted = system + keep_first + [("turn", COMPACT_MARKER)] + tail
    if size(compacted) > budget:
        return [("system", _shrink("\n\n".join(t for _k, t in compacted), budget, "prompt")[0])], True
    return compacted, True


# --------------------------------------------------------------------------- #
# Upstream soft errors, reasoning signatures, stop sequences
# --------------------------------------------------------------------------- #

def detect_upstream_error(text):
    '''Classify a short DeepSeek answer that is really an error notice.'''
    if not isinstance(text, str):
        return None
    sample = text.strip()
    if not sample or len(sample) > 400:
        return None
    lowered = sample.lower()
    for kind, markers in _UPSTREAM_ERRORS:
        for marker in markers:
            if marker.lower() in lowered:
                return kind
    return None


def thinking_signature(text):
    '''Opaque, non-empty signature for an Anthropic thinking block.'''
    digest = hashlib.sha256((text or "").encode("utf-8")).digest()
    return base64.b64encode(b"deepseek-web:" + digest[:24]).decode("ascii")


def encrypted_reasoning(text, limit=12000):
    '''Opaque encrypted_content for a Responses reasoning item.'''
    if not text:
        return None
    payload = (text or "")[:limit].encode("utf-8")
    return base64.b64encode(gzip.compress(payload, 6)).decode("ascii")


class StopFilter:
    '''Hold back enough text that a stop sequence can never leak through.'''

    def __init__(self, stops):
        self.stops = [stop for stop in (stops or []) if isinstance(stop, str) and stop]
        self.hold = max((len(stop) for stop in self.stops), default=0)
        self.buffer = ""
        self.hit = False

    def feed(self, text):
        if self.hit or not text:
            return ""
        if not self.stops:
            return text
        self.buffer += text
        cut = -1
        for stop in self.stops:
            index = self.buffer.find(stop)
            if index != -1 and (cut == -1 or index < cut):
                cut = index
        if cut != -1:
            out = self.buffer[:cut]
            self.buffer = ""
            self.hit = True
            return out
        if len(self.buffer) > self.hold:
            out = self.buffer[:-self.hold]
            self.buffer = self.buffer[-self.hold:]
            return out
        return ""

    def flush(self):
        if self.hit:
            return ""
        out, self.buffer = self.buffer, ""
        return out
