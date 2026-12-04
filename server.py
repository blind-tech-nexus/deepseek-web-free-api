#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
DeepSeek API Server - OpenAI / Anthropic compatible gateway for DeepSeek.

Endpoints
    POST /v1/chat/completions     OpenAI Chat Completions (stream + non-stream)
    POST /v1/responses            OpenAI Responses API (stream + non-stream)
    POST /v1/messages             Anthropic Messages API (Claude Code)
    POST /v1/completions          Legacy OpenAI text completions
    POST /v1/files                Upload a file (image or document)
    GET  /v1/files                List uploaded files
    GET  /v1/files/<id>           Retrieve one file
    DELETE /v1/files/<id>         Forget one file
    GET  /v1/models               Model list
    GET  /v1/models/<id>          One model
    GET  /health, /readyz         Liveness / readiness
    GET  /ui                      Minimal browser client

Notes
    The DeepSeek web chat has no native tool calling, so tools are declared in
    the prompt and parsed out of the answer (see `openai_compat`). Attachments
    are uploaded to `api/v0/file/upload_file` and referenced by `ref_file_ids`,
    with a local text-extraction fallback for text/markdown/Office files.

    Streaming is driven by the client's `on_event` callback, so no stdout
    capture is involved: `think` events become reasoning deltas and `response`
    events become content deltas.
'''

import argparse
import hashlib
import json
import os
import queue
import threading
import time
import uuid

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

from DeepSeekAPI import DeepSeekChat, resolve_model_config
from DeepSeekAPI.attachments import (
    AttachmentError,
    FileRegistry,
    MAX_DOCUMENT_BYTES,
    extract_text,
    load_attachment,
    public_file_object,
    sniff_mime,
)
import openai_compat as oc


class ASGIApp:
    '''ASGI front-end for the WSGI Flask application.

    Flask is WSGI, so `uvicorn server:app` used to fail at request time with
    ``TypeError: Flask.__call__() missing 1 required positional argument:
    'start_response'``. Uvicorn also sniffs a *synchronous* ``__call__`` as
    ASGI2 and calls it with ``scope`` only, so this front-end is deliberately a
    coroutine function and bridges each HTTP request to Flask through asgiref
    (which also streams SSE bodies chunk by chunk).

    The plain WSGI application stays available as ``server:flask_app`` for
    gunicorn/waitress, and ``python server.py`` runs it directly.
    '''

    def __init__(self, wsgi_application):
        self.wsgi_application = wsgi_application
        self._bridge = None

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "lifespan":
            await self._lifespan(receive, send)
            return
        if self._bridge is None:
            try:
                from asgiref.wsgi import WsgiToAsgi
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise RuntimeError(
                    "ASGI support requires the 'asgiref' package "
                    "(pip install asgiref). Alternatively run the WSGI server "
                    "with 'python server.py' or 'gunicorn server:flask_app'."
                ) from exc
            self._bridge = WsgiToAsgi(self.wsgi_application)
        await self._bridge(scope, receive, send)

    @staticmethod
    async def _lifespan(receive, send):
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return


flask_app = Flask(__name__)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_MODEL = oc.DEFAULT_MODEL
MAX_SESSIONS = int(os.environ.get("DEEPSEEK_MAX_SESSIONS", "32"))
MAX_ATTACHMENTS = int(os.environ.get("DEEPSEEK_MAX_ATTACHMENTS", "16"))
MAX_INLINE_FILE_CHARS = int(os.environ.get("DEEPSEEK_MAX_INLINE_FILE_CHARS", "200000"))
MAX_FILE_BYTES = int(os.environ.get("DEEPSEEK_MAX_FILE_BYTES", str(MAX_DOCUMENT_BYTES)))
MAX_BODY_BYTES = int(os.environ.get("DEEPSEEK_MAX_BODY_BYTES", str(160 * 1024 * 1024)))
MAX_STORED_RESPONSES = int(os.environ.get("DEEPSEEK_MAX_STORED_RESPONSES", "256"))

flask_app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
flask_app.config["JSON_SORT_KEYS"] = False

FILES = FileRegistry(max_files=int(os.environ.get("DEEPSEEK_MAX_FILES", "256")))

_SESSIONS = {}
_SESSIONS_ORDER = []
_SESSIONS_LOCK = threading.Lock()

_RESPONSES = {}
_RESPONSES_ORDER = []
_RESPONSES_LOCK = threading.Lock()

_DEFAULT_CREDENTIALS = None
_CREDENTIALS_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #

def _load_credentials_file(path="tokens"):
    try:
        with open(path) as handle:
            lines = [line.strip() for line in handle.read().strip().split("\n") if line.strip()]
    except OSError:
        return None
    if len(lines) >= 2:
        return lines[0], lines[1]
    return None


def default_credentials():
    '''Credentials used when a request does not carry its own.'''
    global _DEFAULT_CREDENTIALS
    with _CREDENTIALS_LOCK:
        if _DEFAULT_CREDENTIALS is None:
            session_id = os.environ.get("DS_SESSION_ID")
            token = os.environ.get("AUTHORIZATION_TOKEN")
            if session_id and token:
                _DEFAULT_CREDENTIALS = (session_id, token)
            else:
                _DEFAULT_CREDENTIALS = _load_credentials_file() or (None, None)
        return _DEFAULT_CREDENTIALS


def _bearer_value():
    header = request.headers.get("Authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return (request.headers.get("x-api-key") or "").strip()


def request_credentials():
    '''Resolve per-request DeepSeek credentials.

    Accepted forms:
      * `X-DeepSeek-Session-Id` + `X-DeepSeek-Token` headers,
      * `Authorization: Bearer <ds_session_id>:<token>` (what the bundled UI
        sends),
      * environment variables / a `tokens` file.
    '''
    session_id = (request.headers.get("X-DeepSeek-Session-Id") or "").strip()
    token = (request.headers.get("X-DeepSeek-Token") or "").strip()
    if session_id and token:
        return session_id, token

    value = _bearer_value()
    proxy_key = os.environ.get("PROXY_API_KEY")
    if proxy_key:
        if value == proxy_key:
            return default_credentials()
        if value and ":" not in value:
            raise oc.ApiError(
                "Invalid API key.", 401, type="authentication_error", code="invalid_api_key"
            )

    if value and ":" in value:
        left, right = value.split(":", 1)
        if left.strip() and right.strip():
            return left.strip(), right.strip()

    if value and not proxy_key and os.environ.get("REQUIRE_CLIENT_CREDENTIALS") == "1":
        raise oc.ApiError(
            "Send `Authorization: Bearer <ds_session_id>:<token>`.",
            401, type="authentication_error", code="missing_credentials",
        )

    credentials = default_credentials()
    if not credentials[0] or not credentials[1]:
        raise oc.ApiError(
            "DeepSeek credentials are not configured. Set DS_SESSION_ID and "
            "AUTHORIZATION_TOKEN, create a 'tokens' file, or send "
            "'Authorization: Bearer <ds_session_id>:<token>'.",
            401, type="authentication_error", code="missing_credentials",
        )
    return credentials


# --------------------------------------------------------------------------- #
# Session pool
# --------------------------------------------------------------------------- #

def get_client(credentials, scope=None):
    '''Return a DeepSeekChat, reusing one per (account, client key).'''
    session_id, token = credentials
    if not session_id or not token:
        raise oc.ApiError(
            "DeepSeek credentials are not configured.", 401,
            type="authentication_error", code="missing_credentials",
        )
    if not scope:
        return DeepSeekChat(session_id, token)

    key = (hashlib.sha256(token.encode("utf-8")).hexdigest()[:16], str(scope))
    with _SESSIONS_LOCK:
        chat = _SESSIONS.get(key)
        if chat is not None:
            return chat
        if len(_SESSIONS) >= MAX_SESSIONS and _SESSIONS_ORDER:
            oldest = _SESSIONS_ORDER.pop(0)
            _SESSIONS.pop(oldest, None)
        chat = DeepSeekChat(session_id, token)
        _SESSIONS[key] = chat
        _SESSIONS_ORDER.append(key)
        return chat


# --------------------------------------------------------------------------- #
# Response store (for `previous_response_id`)
# --------------------------------------------------------------------------- #

def store_response(record):
    with _RESPONSES_LOCK:
        _RESPONSES[record["id"]] = record
        _RESPONSES_ORDER.append(record["id"])
        while len(_RESPONSES_ORDER) > MAX_STORED_RESPONSES:
            oldest = _RESPONSES_ORDER.pop(0)
            _RESPONSES.pop(oldest, None)


def load_response(response_id):
    with _RESPONSES_LOCK:
        return _RESPONSES.get(str(response_id))


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

def request_json():
    if not request.data:
        raise oc.ApiError("Request body must be a JSON object.", 400)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise oc.ApiError(
            "Request body must be a JSON object.",
            400, code="invalid_json",
        )
    return data


def resolve_flags(options):
    try:
        model_type, thinking, effort = resolve_model_config(
            options.get("model"),
            options.get("thinking"),
            options.get("reasoning_effort"),
        )
    except ValueError as exc:
        raise oc.ApiError(str(exc), 400, param="reasoning_effort") from exc
    return {
        "model_type": model_type,
        "thinking": bool(thinking),
        "effort": effort,
        "search": bool(options.get("search")),
    }


def _inline_block(name, text, mime=None):  # noqa: D401 - tiny formatter
    attributes = f'name="{name}"'
    if mime:
        attributes += f' type="{mime}"'
    return f"<file {attributes}>\n{text.strip()}\n</file>"


def resolve_attachments(entries, chat):
    '''Upload attachments to DeepSeek, or inline them as text.'''
    ref_ids = []
    inline = []
    inline_chars = 0
    errors = []

    for entry in (entries or [])[:MAX_ATTACHMENTS]:
        name = entry.get("name") or "file"

        if entry.get("source") == "file_id":
            record = FILES.get(entry.get("file_id"))
            if record is None:
                raise oc.ApiError(
                    f"Unknown file id '{entry.get('file_id')}'.",
                    400, param="messages.content.file_id", code="invalid_file_id",
                )
            if record.get("upstream_id"):
                if record["upstream_id"] not in ref_ids:
                    ref_ids.append(record["upstream_id"])
                continue
            if record.get("text"):
                if inline_chars < MAX_INLINE_FILE_CHARS:
                    inline.append(_inline_block(record.get("filename") or name,
                                                record["text"], record.get("mime")))
                    inline_chars += len(record["text"])
                continue
            raise oc.ApiError(
                f"File '{record.get('filename')}' has no usable content "
                f"({record.get('error') or 'no text could be extracted'}).",
                400, param="messages.content.file_id", code="file_unavailable",
            )

        try:
            blob = load_attachment(entry, max_bytes=MAX_FILE_BYTES)
        except AttachmentError as exc:
            raise oc.ApiError(str(exc), 400, param="messages.content") from exc

        upload = chat.upload_file(blob["bytes"], blob["name"], blob["mime"])
        if upload.get("ok"):
            file_id = upload["file_id"]
            if file_id not in ref_ids:
                ref_ids.append(file_id)
            continue

        text = extract_text(blob["name"], blob["bytes"], blob["mime"])
        if text:
            if inline_chars < MAX_INLINE_FILE_CHARS:
                inline.append(_inline_block(blob["name"], text, blob["mime"]))
                inline_chars += len(text)
            continue

        errors.append(f"{blob['name']}: {upload.get('error') or 'not accepted'}")

    if errors and not ref_ids and not inline:
        raise oc.ApiError(
            "Could not attach the requested file(s) to DeepSeek: " + "; ".join(errors),
            502, type="upstream_error", code="file_upload_failed",
        )
    return ref_ids, "\n\n".join(inline)


def prepare_prompt(options, chat, max_chars=None, fresh=False):
    '''Render one DeepSeek prompt, budgeted below the web input cap.

    `fresh=True` ignores the remote chat session and sends the full transcript,
    which is what the recovery path uses after the session itself is full.
    '''
    transcript = fresh or options.get("session_key") is None
    entries = oc.collect_attachments(options["messages"])
    ref_ids, inline_text = resolve_attachments(entries, chat)
    built = oc.build_prompt(
        options["messages"],
        instructions=options.get("instructions"),
        tools=options["tools"],
        tool_choice=options["tool_choice"],
        response_format=options["response_format"],
        transcript=transcript,
        context_text=inline_text or None,
        max_chars=max_chars or oc.DEFAULT_MAX_PROMPT_CHARS,
    )
    prompt = built["prompt"]

    max_tokens = options.get("max_tokens")
    if max_tokens:
        prompt += (
            f"\n\n(Keep the answer within roughly {max_tokens} tokens; "
            "stop at a natural boundary.)"
        )

    if not prompt.strip():
        raise oc.ApiError(
            "No prompt content found in the request.", 400, param="messages"
        )
    return prompt, ref_ids


def upstream_api_error(message):
    '''Map a DeepSeek soft error (HTTP 200 with an error notice) to an ApiError.'''
    kind = oc.detect_upstream_error(message)
    if kind == "auth":
        return oc.ApiError(
            "DeepSeek rejected the credentials (the web token expired or was "
            "signed out). Refresh DS_SESSION_ID / AUTHORIZATION_TOKEN or send "
            "'Authorization: Bearer <ds_session_id>:<token>'.",
            401, type="authentication_error", code="invalid_credentials",
        )
    if kind == "context_length":
        error = oc.ApiError(
            "The prompt is larger than DeepSeek's web input limit "
            f"(~{oc.DEFAULT_MAX_PROMPT_CHARS} characters). The gateway compacted "
            "the conversation as far as it can; send less history or a larger "
            "DEEPSEEK_MAX_PROMPT_CHARS.",
            400, param="messages", code="context_length_exceeded",
        )
        error.context_overflow = True
        return error
    if kind == "conversation_limit":
        error = oc.ApiError(
            "This DeepSeek chat has reached its message limit.",
            400, param="messages", code="conversation_too_long",
        )
        error.context_overflow = True
        error.reset_session = True
        return error
    if kind == "rate_limit":
        return oc.ApiError(
            str(message)[:300], 429,
            type="rate_limit_error", code="rate_limit_exceeded",
        )
    return None


def call_deepseek(chat, prompt, flags, ref_ids, on_event=None):
    result = chat.send_message(
        prompt,
        printing=False,
        thinking_enabled=flags["thinking"],
        search_enabled=flags["search"],
        model_type=flags["model_type"],
        reasoning_effort=flags["effort"],
        on_event=on_event,
        ref_file_ids=ref_ids,
    )
    if not result.get("ok"):
        status = result.get("status_code")
        message = str(result.get("content") or "DeepSeek request failed.")
        if status in (401, 403):
            raise oc.ApiError(
                "DeepSeek rejected the credentials.", 401,
                type="authentication_error", code="invalid_credentials",
            )
        detected = upstream_api_error(message)
        if detected is not None:
            raise detected
        if status == 429:
            raise oc.ApiError(
                "DeepSeek rate limit reached.", 429,
                type="rate_limit_error", code="rate_limit_exceeded",
            )
        raise oc.ApiError(message, 502, type="upstream_error", code="upstream_failure")

    content = result.get("content") or {}
    detected = upstream_api_error(content.get("response"))
    if detected is not None:
        raise detected
    return content


def complete_once(options, chat, flags):
    '''Run one non-streaming completion, retrying once after a context overflow.

    A fresh DeepSeek chat plus a harder compaction is enough for an agent loop
    to keep going instead of dying on "内容超长，请删减后再试".
    '''
    prompt, ref_ids = prepare_prompt(options, chat)
    try:
        return call_deepseek(chat, prompt, flags, ref_ids), prompt
    except oc.ApiError as exc:
        if not getattr(exc, "context_overflow", False):
            raise
        chat.reset_session()
        prompt, ref_ids = prepare_prompt(
            options, chat, max_chars=int(oc.DEFAULT_MAX_PROMPT_CHARS * 0.4), fresh=True
        )
        return call_deepseek(chat, prompt, flags, ref_ids), prompt


def finalize(content, prompt, tool_names, response_format):
    '''Turn a raw DeepSeek answer into (text, thought, calls, usage, finish).'''
    raw_text = content.get("response") or ""
    thought = content.get("thought") or ""

    if tool_names:
        text, calls = oc.extract_tool_calls(raw_text, tool_names)
    else:
        text, calls = oc.clean_assistant_text(raw_text), []

    text = oc.apply_response_format(text, response_format)
    usage = oc.build_usage(prompt, text, thought, content.get("token_usage"))
    finish_reason = "tool_calls" if calls else "stop"
    return text, thought, calls, usage, finish_reason


def apply_stop(text, stops):
    if not stops or not text:
        return text
    cut = len(text)
    for stop in stops:
        index = text.find(stop)
        if index != -1:
            cut = min(cut, index)
    return text[:cut]


def chunk_text(text, size=160):
    for index in range(0, len(text), size):
        yield text[index:index + size]


def sse(payload):
    if isinstance(payload, str):
        return f"data: {payload}\n\n"
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def sse_event(event, payload):
    return f"event: {event}\ndata: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def sse_headers():
    return {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        "Content-Type": "text/event-stream; charset=utf-8",
    }


def start_worker(chat, prompt, flags, ref_ids, rebuild=None):
    '''Run the upstream call on a thread and stream events through a queue.

    When the prompt is rejected as too long before any content was produced,
    `rebuild()` supplies a fresh remote chat and a more compacted prompt and the
    call is retried once, so the client never sees that soft error.
    '''
    events = queue.Queue()

    def worker():
        current_chat, current_prompt, current_refs = chat, prompt, ref_ids
        emitted = [False]

        def emit(kind, payload):
            if kind in ("think", "response", "search"):
                emitted[0] = True
            events.put((kind, payload))

        try:
            for attempt in (0, 1):
                try:
                    content = call_deepseek(
                        current_chat, current_prompt, flags, current_refs, on_event=emit
                    )
                    if isinstance(content, dict):
                        # The retry may have used a compacted prompt; usage must
                        # describe the prompt that actually produced this answer.
                        content["prompt_used"] = current_prompt
                    events.put(("__result__", content))
                    break
                except oc.ApiError as exc:
                    retryable = (
                        getattr(exc, "context_overflow", False)
                        and attempt == 0
                        and not emitted[0]
                        and rebuild is not None
                    )
                    if not retryable:
                        events.put(("__api_error__", exc))
                        break
                    try:
                        current_chat, current_prompt, current_refs = rebuild()
                    except oc.ApiError as rebuild_error:
                        events.put(("__api_error__", rebuild_error))
                        break
        except Exception as exc:  # noqa: BLE001 - must reach the HTTP client
            events.put(("__error__", str(exc)))
        finally:
            events.put(("__done__", None))

    threading.Thread(target=worker, daemon=True).start()
    return events


# --------------------------------------------------------------------------- #
# Chat Completions
# --------------------------------------------------------------------------- #

def _rebuild(chat, options):
    '''Fresh remote chat + harder compaction, used after a context overflow.'''
    chat.reset_session()
    prompt, ref_ids = prepare_prompt(
        options, chat, max_chars=int(oc.DEFAULT_MAX_PROMPT_CHARS * 0.4), fresh=True
    )
    return chat, prompt, ref_ids


def _chat_stream(options, chat, prompt, ref_ids, flags):
    completion_id = oc.new_id("chatcmpl")
    created = oc.now()
    model = options["model"]
    tool_names = [tool["name"] for tool in options["tools"]]
    buffered = bool(tool_names)
    include_usage = options.get("include_usage", False)
    stops = options.get("stop") or []

    events = start_worker(
        chat, prompt, flags, ref_ids, rebuild=lambda: _rebuild(chat, options)
    )

    def generate():
        yield sse(oc.chat_chunk(completion_id, model, created,
                                {"role": "assistant", "content": ""}))
        text_parts = []
        think_parts = []
        content = None
        error = None
        stop_filter = oc.StopFilter(stops) if stops and not buffered else None

        while True:
            kind, payload = events.get()
            if kind == "__done__":
                break
            if kind == "__api_error__":
                error = payload
                break
            if kind == "__error__":
                error = oc.ApiError(str(payload), 502, type="upstream_error",
                                    code="upstream_failure")
                break
            if kind == "__result__":
                content = payload
                continue
            if kind == "think":
                # Reasoning is always streamed: it is never part of a tool call
                # and keeps long agent turns from looking stalled.
                think_parts.append(payload)
                yield sse(oc.chat_chunk(completion_id, model, created,
                                        {"reasoning_content": payload}))
            elif kind == "response":
                text_parts.append(payload)
                if stop_filter is not None:
                    piece = stop_filter.feed(payload)
                    if piece:
                        yield sse(oc.chat_chunk(completion_id, model, created,
                                                {"content": piece}))
                    if stop_filter.hit:
                        break
                elif not buffered:
                    yield sse(oc.chat_chunk(completion_id, model, created,
                                            {"content": payload}))
            else:
                continue

        if error is not None:
            yield sse(error.payload())
            yield sse("[DONE]")
            return

        if stop_filter is not None:
            piece = stop_filter.flush()
            if piece:
                yield sse(oc.chat_chunk(completion_id, model, created,
                                        {"content": piece}))

        content = content or {}
        prompt = content.get("prompt_used") or prompt
        raw_text = content.get("response") or "".join(text_parts)
        thought = content.get("thought") or "".join(think_parts)
        if tool_names:
            text, calls = oc.extract_tool_calls(raw_text, tool_names)
        else:
            text, calls = oc.clean_assistant_text(raw_text), []
        text = apply_stop(oc.apply_response_format(text, options["response_format"]), stops)

        usage = oc.build_usage(prompt, text, thought, content.get("token_usage"))

        if buffered:
            for text_chunk in chunk_text(text):
                yield sse(oc.chat_chunk(completion_id, model, created,
                                        {"content": text_chunk}))
            for delta in oc.tool_call_deltas(calls):
                yield sse(oc.chat_chunk(completion_id, model, created, delta))

        finish_reason = "tool_calls" if calls else "stop"
        yield sse(oc.chat_chunk(completion_id, model, created, {},
                                finish_reason=finish_reason))
        if include_usage:
            yield sse({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": usage,
            })
        yield sse("[DONE]")

    return Response(stream_with_context(generate()), headers=sse_headers())


@flask_app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    options = oc.parse_chat_request(request_json())
    credentials = request_credentials()
    chat = get_client(credentials, options.get("session_key"))
    prompt, ref_ids = prepare_prompt(options, chat)
    flags = resolve_flags(options)

    if options["stream"]:
        return _chat_stream(options, chat, prompt, ref_ids, flags)

    content, prompt = complete_once(options, chat, flags)
    text, thought, calls, usage, finish_reason = finalize(
        content, prompt, [tool["name"] for tool in options["tools"]],
        options["response_format"],
    )
    text = apply_stop(text, options.get("stop") or [])

    return jsonify(oc.chat_completion(
        oc.new_id("chatcmpl"), options["model"], oc.now(),
        text=text, thought=thought, tool_calls=calls, usage=usage,
        finish_reason=finish_reason,
    ))


# --------------------------------------------------------------------------- #
# Responses API
# --------------------------------------------------------------------------- #

def _responses_base(options, response_id, created_at, status, output=None, usage=None,
                    error=None):
    return oc.response_object(
        response_id,
        options["model"],
        created_at,
        status=status,
        output=output or [],
        usage=usage,
        instructions=options.get("instructions"),
        max_output_tokens=options.get("max_tokens"),
        temperature=options.get("temperature") if options.get("temperature") is not None else 1.0,
        top_p=options.get("top_p") if options.get("top_p") is not None else 1.0,
        tool_choice=options.get("tool_choice_raw") or "auto",
        tools=options.get("tools_raw") or [],
        text_format=options.get("text_format_raw"),
        previous_response_id=options.get("previous_response_id"),
        metadata=options.get("metadata"),
        user=options.get("user"),
        reasoning_effort=options.get("reasoning_effort"),
        parallel_tool_calls=options.get("parallel_tool_calls", True),
        error=error,
    )


def _responses_output(text, thought, calls, options=None):
    options = options or {}
    include_encrypted = "reasoning.encrypted_content" in (options.get("include") or [])
    summary = thought if options.get("reasoning_summary") else None
    output = []
    if thought:
        output.append(
            oc.response_reasoning_item(
                oc.new_id("rs"), thought,
                encrypted_content=(
                    oc.encrypted_reasoning(thought) if include_encrypted else None
                ),
                summary=summary,
            )
        )
    if text:
        output.append(oc.response_message_item(oc.new_id("msg"), text))
    for call in calls:
        output.append(
            oc.response_function_call_item(
                oc.new_id("fc"), call["id"],
                call["function"]["name"], call["function"]["arguments"],
            )
        )
    return output


def _responses_stream(options, chat, prompt, ref_ids, flags):
    response_id = oc.new_id("resp")
    created_at = oc.now()
    tool_names = [tool["name"] for tool in options["tools"]]
    buffered = bool(tool_names)
    summary_mode = bool(options.get("reasoning_summary"))
    include_encrypted = "reasoning.encrypted_content" in (options.get("include") or [])

    events = start_worker(
        chat, prompt, flags, ref_ids, rebuild=lambda: _rebuild(chat, options)
    )
    thought_item_id = oc.new_id("rs")
    message_item_id = oc.new_id("msg")

    def generate():
        sequence = [0]

        def emit(event_type, **fields):
            payload = {"type": event_type, "sequence_number": sequence[0]}
            sequence[0] += 1
            payload.update(fields)
            return sse(payload)

        yield emit("response.created",
                   response=_responses_base(options, response_id, created_at, "in_progress"))
        yield emit("response.in_progress",
                   response=_responses_base(options, response_id, created_at, "in_progress"))

        text_parts, think_parts = [], []
        content = None
        error = None
        output = []
        next_index = 0
        reasoning_index = None
        message_index = None
        reasoning_open = False
        message_open = False
        summary_part_open = False

        while True:
            kind, payload = events.get()
            if kind == "__done__":
                break
            if kind == "__api_error__":
                error = payload
                break
            if kind == "__error__":
                error = oc.ApiError(str(payload), 502, type="upstream_error",
                                    code="upstream_failure")
                break
            if kind == "__result__":
                content = payload
                continue

            if kind == "think":
                think_parts.append(payload)
                if not reasoning_open:
                    reasoning_open = True
                    reasoning_index = next_index
                    next_index += 1
                    yield emit(
                        "response.output_item.added",
                        output_index=reasoning_index,
                        item={"id": thought_item_id, "type": "reasoning",
                              "summary": [], "content": []},
                    )
                if summary_mode:
                    if not summary_part_open:
                        summary_part_open = True
                        yield emit(
                            "response.reasoning_summary_part.added",
                            item_id=thought_item_id, output_index=reasoning_index,
                            summary_index=0,
                            part={"type": "summary_text", "text": ""},
                        )
                    yield emit(
                        "response.reasoning_summary_text.delta",
                        item_id=thought_item_id, output_index=reasoning_index,
                        summary_index=0, delta=payload,
                    )
                else:
                    yield emit(
                        "response.reasoning_text.delta",
                        item_id=thought_item_id, output_index=reasoning_index,
                        content_index=0, delta=payload,
                    )
            elif kind == "response":
                text_parts.append(payload)
                if buffered:
                    continue
                if not message_open:
                    message_open = True
                    message_index = next_index
                    next_index += 1
                    yield emit(
                        "response.output_item.added",
                        output_index=message_index,
                        item={"id": message_item_id, "type": "message",
                              "status": "in_progress", "role": "assistant",
                              "content": []},
                    )
                    yield emit(
                        "response.content_part.added",
                        item_id=message_item_id, output_index=message_index,
                        content_index=0,
                        part={"type": "output_text", "text": "", "annotations": []},
                    )
                yield emit(
                    "response.output_text.delta",
                    item_id=message_item_id, output_index=message_index,
                    content_index=0, delta=payload,
                )

        if error is not None:
            failed = _responses_base(options, response_id, created_at, "failed")
            failed["error"] = {"code": error.code or "upstream_error",
                               "message": error.message}
            yield emit("response.failed", response=failed)
            return

        content = content or {}
        prompt = content.get("prompt_used") or prompt
        raw_text = content.get("response") or "".join(text_parts)
        thought = content.get("thought") or "".join(think_parts)
        if tool_names:
            text, calls = oc.extract_tool_calls(raw_text, tool_names)
        else:
            text, calls = oc.clean_assistant_text(raw_text), []
        text = oc.apply_response_format(text, options["response_format"])
        usage = oc.build_usage(prompt, text, thought, content.get("token_usage"))

        if reasoning_open:
            if summary_mode:
                if summary_part_open:
                    yield emit(
                        "response.reasoning_summary_text.done",
                        item_id=thought_item_id, output_index=reasoning_index,
                        summary_index=0, text=thought,
                    )
                    yield emit(
                        "response.reasoning_summary_part.done",
                        item_id=thought_item_id, output_index=reasoning_index,
                        summary_index=0,
                        part={"type": "summary_text", "text": thought},
                    )
            else:
                yield emit("response.reasoning_text.done",
                           item_id=thought_item_id, output_index=reasoning_index,
                           content_index=0, text=thought)
            item = oc.response_reasoning_item(
                thought_item_id, thought,
                encrypted_content=(
                    oc.encrypted_reasoning(thought) if include_encrypted else None
                ),
                summary=thought if summary_mode else None,
            )
            output.append((reasoning_index, item))
            yield emit("response.output_item.done",
                       output_index=reasoning_index, item=item)

        if message_open:
            yield emit("response.output_text.done",
                       item_id=message_item_id, output_index=message_index,
                       content_index=0, text=text)
            part = {"type": "output_text", "text": text,
                    "annotations": [], "logprobs": []}
            yield emit("response.content_part.done",
                       item_id=message_item_id, output_index=message_index,
                       content_index=0, part=part)
            item = oc.response_message_item(message_item_id, text)
            output.append((message_index, item))
            yield emit("response.output_item.done",
                       output_index=message_index, item=item)
        elif text:
            index = next_index
            next_index += 1
            yield emit("response.output_item.added", output_index=index,
                       item={"id": message_item_id, "type": "message",
                             "status": "in_progress", "role": "assistant",
                             "content": []})
            yield emit("response.content_part.added", item_id=message_item_id,
                       output_index=index, content_index=0,
                       part={"type": "output_text", "text": "", "annotations": []})
            for piece in chunk_text(text):
                yield emit("response.output_text.delta", item_id=message_item_id,
                           output_index=index, content_index=0, delta=piece)
            yield emit("response.output_text.done", item_id=message_item_id,
                       output_index=index, content_index=0, text=text)
            part = {"type": "output_text", "text": text,
                    "annotations": [], "logprobs": []}
            yield emit("response.content_part.done", item_id=message_item_id,
                       output_index=index, content_index=0, part=part)
            item = oc.response_message_item(message_item_id, text)
            output.append((index, item))
            yield emit("response.output_item.done", output_index=index, item=item)

        for call in calls:
            index = next_index
            next_index += 1
            item_id = oc.new_id("fc")
            arguments = call["function"]["arguments"]
            yield emit("response.output_item.added", output_index=index,
                       item={"id": item_id, "type": "function_call",
                             "status": "in_progress", "call_id": call["id"],
                             "name": call["function"]["name"], "arguments": ""})
            for piece in chunk_text(arguments):
                yield emit("response.function_call_arguments.delta",
                           item_id=item_id, output_index=index, delta=piece)
            yield emit("response.function_call_arguments.done",
                       item_id=item_id, output_index=index, arguments=arguments)
            item = oc.response_function_call_item(
                item_id, call["id"], call["function"]["name"], arguments
            )
            output.append((index, item))
            yield emit("response.output_item.done", output_index=index, item=item)

        output_items = [item for _index, item in sorted(output, key=lambda pair: pair[0])]
        completed = _responses_base(
            options, response_id, created_at, "completed",
            output=output_items, usage=oc.responses_usage(usage),
        )
        store_response({
            "id": response_id,
            "messages": options["messages"],
            "output": output_items,
            "created_at": created_at,
        })
        yield emit("response.completed", response=completed)

    return Response(stream_with_context(generate()), headers=sse_headers())


@flask_app.route("/v1/responses", methods=["POST"])
def responses_create():
    options = oc.parse_responses_request(request_json())

    messages = list(options["messages"])
    if options.get("previous_response_id"):
        record = load_response(options["previous_response_id"])
        if record is None:
            raise oc.ApiError(
                f"Unknown previous_response_id '{options['previous_response_id']}'.",
                400, param="previous_response_id", code="invalid_previous_response_id",
            )
        messages = (
            list(record.get("messages") or [])
            + oc.messages_from_output_items(record.get("output"))
            + messages
        )
    options["messages"] = messages

    credentials = request_credentials()
    chat = get_client(credentials, options.get("session_key"))
    prompt, ref_ids = prepare_prompt(options, chat)
    flags = resolve_flags(options)

    if options["stream"]:
        return _responses_stream(options, chat, prompt, ref_ids, flags)

    content, prompt = complete_once(options, chat, flags)
    text, thought, calls, usage, _finish = finalize(
        content, prompt, [tool["name"] for tool in options["tools"]],
        options["response_format"],
    )

    output = _responses_output(text, thought, calls, options)
    created_at = oc.now()
    response_id = oc.new_id("resp")
    body = _responses_base(
        options, response_id, created_at, "completed",
        output=output, usage=oc.responses_usage(usage),
    )
    store_response({
        "id": response_id,
        "messages": messages,
        "output": output,
        "created_at": created_at,
    })
    return jsonify(body)


@flask_app.route("/v1/responses/<response_id>", methods=["GET"])
def responses_get(response_id):
    record = load_response(response_id)
    if record is None:
        raise oc.ApiError(
            f"Unknown response '{response_id}'.", 404,
            type="invalid_request_error", code="not_found",
        )
    return jsonify({
        "id": record["id"],
        "object": "response",
        "created_at": record["created_at"],
        "status": "completed",
        "output": record["output"],
    })


# --------------------------------------------------------------------------- #
# Anthropic Messages
# --------------------------------------------------------------------------- #

def _anthropic_stop_reason(calls):
    return "tool_use" if calls else "end_turn"


@flask_app.route("/v1/messages/count_tokens", methods=["POST"])
def anthropic_count_tokens():
    options = oc.parse_anthropic_request(request_json())
    built = oc.build_prompt(
        options["messages"],
        instructions=options.get("instructions"),
        tools=options["tools"],
        tool_choice=options["tool_choice"],
        response_format=options["response_format"],
    )
    return jsonify({"input_tokens": oc.estimate_tokens(built["prompt"])})


@flask_app.route("/v1/messages", methods=["POST"])
@flask_app.route("/anthropic/v1/messages", methods=["POST"])
def anthropic_messages():
    options = oc.parse_anthropic_request(request_json())
    credentials = request_credentials()
    chat = get_client(credentials, options.get("session_key"))
    prompt, ref_ids = prepare_prompt(options, chat)
    flags = resolve_flags(options)
    tool_names = [tool["name"] for tool in options["tools"]]
    message_id = oc.new_id("msg")

    if not options["stream"]:
        content, prompt = complete_once(options, chat, flags)
        text, thought, calls, usage, _finish = finalize(
            content, prompt, tool_names, options["response_format"]
        )
        text = apply_stop(text, options.get("stop") or [])
        return jsonify(oc.anthropic_message(
            message_id, options["model"], text=text, thought=thought,
            tool_calls=calls, stop_reason=_anthropic_stop_reason(calls),
            usage=usage,
        ))

    events = start_worker(
        chat, prompt, flags, ref_ids, rebuild=lambda: _rebuild(chat, options)
    )
    buffered = bool(tool_names)
    stops = options.get("stop") or []

    def generate():
        yield sse_event("message_start", {
            "type": "message_start",
            "message": {
                "id": message_id, "type": "message", "role": "assistant",
                "model": options["model"], "content": [],
                "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": oc.estimate_tokens(prompt), "output_tokens": 0},
            },
        })

        text_parts, think_parts = [], []
        content = None
        error = None
        next_index = 0
        text_index = None
        think_index = None
        open_blocks = []
        stop_filter = oc.StopFilter(stops) if stops and not buffered else None

        while True:
            kind, payload = events.get()
            if kind == "__done__":
                break
            if kind in ("__api_error__", "__error__"):
                error = payload if isinstance(payload, oc.ApiError) else oc.ApiError(
                    str(payload), 502, type="upstream_error", code="upstream_failure"
                )
                break
            if kind == "__result__":
                content = payload
                continue
            if kind == "think":
                think_parts.append(payload)
                if think_index is None:
                    think_index = next_index
                    next_index += 1
                    open_blocks.append(think_index)
                    yield sse_event("content_block_start", {
                        "type": "content_block_start", "index": think_index,
                        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                    })
                yield sse_event("content_block_delta", {
                    "type": "content_block_delta", "index": think_index,
                    "delta": {"type": "thinking_delta", "thinking": payload},
                })
            elif kind == "response":
                text_parts.append(payload)
                if buffered:
                    continue
                # Thinking must be sealed (signature_delta + content_block_stop)
                # before the text block opens.
                if think_index is not None and think_index in open_blocks:
                    yield sse_event("content_block_delta", {
                        "type": "content_block_delta", "index": think_index,
                        "delta": {"type": "signature_delta",
                                  "signature": oc.thinking_signature("".join(think_parts))},
                    })
                    yield sse_event("content_block_stop", {
                        "type": "content_block_stop", "index": think_index})
                    open_blocks.remove(think_index)
                if text_index is None:
                    text_index = next_index
                    next_index += 1
                    open_blocks.append(text_index)
                    yield sse_event("content_block_start", {
                        "type": "content_block_start", "index": text_index,
                        "content_block": {"type": "text", "text": ""},
                    })
                piece = payload
                if stop_filter is not None:
                    piece = stop_filter.feed(payload)
                if piece:
                    yield sse_event("content_block_delta", {
                        "type": "content_block_delta", "index": text_index,
                        "delta": {"type": "text_delta", "text": piece},
                    })
                if stop_filter is not None and stop_filter.hit:
                    break

        if error is not None:
            yield sse_event("error", {"type": "error", "error": {
                "type": "api_error", "message": error.message}})
            return

        if stop_filter is not None:
            piece = stop_filter.flush()
            if piece and text_index is not None:
                yield sse_event("content_block_delta", {
                    "type": "content_block_delta", "index": text_index,
                    "delta": {"type": "text_delta", "text": piece},
                })

        content = content or {}
        prompt = content.get("prompt_used") or prompt
        raw_text = content.get("response") or "".join(text_parts)
        thought = content.get("thought") or "".join(think_parts)
        if tool_names:
            text, calls = oc.extract_tool_calls(raw_text, tool_names)
        else:
            text, calls = oc.clean_assistant_text(raw_text), []
        text = apply_stop(text, stops)
        usage = oc.build_usage(prompt, text, thought, content.get("token_usage"))

        if buffered:
            if thought and think_index is None:
                think_index = next_index
                next_index += 1
                yield sse_event("content_block_start", {
                    "type": "content_block_start", "index": think_index,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                })
                for piece in chunk_text(thought):
                    yield sse_event("content_block_delta", {
                        "type": "content_block_delta", "index": think_index,
                        "delta": {"type": "thinking_delta", "thinking": piece},
                    })
                yield sse_event("content_block_delta", {
                    "type": "content_block_delta", "index": think_index,
                    "delta": {"type": "signature_delta",
                              "signature": oc.thinking_signature(thought)},
                })
                yield sse_event("content_block_stop", {
                    "type": "content_block_stop", "index": think_index})
            if text:
                text_index = next_index
                next_index += 1
                yield sse_event("content_block_start", {
                    "type": "content_block_start", "index": text_index,
                    "content_block": {"type": "text", "text": ""},
                })
                for piece in chunk_text(text):
                    yield sse_event("content_block_delta", {
                        "type": "content_block_delta", "index": text_index,
                        "delta": {"type": "text_delta", "text": piece},
                    })
                yield sse_event("content_block_stop", {
                    "type": "content_block_stop", "index": text_index})

        # Seal any block the streamed path left open (thinking without text, or
        # a text block still streaming when a stop sequence fired).
        for index in list(open_blocks):
            if index == think_index and think_index is not None:
                yield sse_event("content_block_delta", {
                    "type": "content_block_delta", "index": index,
                    "delta": {"type": "signature_delta",
                              "signature": oc.thinking_signature("".join(think_parts))},
                })
            yield sse_event("content_block_stop", {
                "type": "content_block_stop", "index": index})
            open_blocks.remove(index)

        for call in calls:
            index = next_index
            next_index += 1
            try:
                arguments = json.loads(call["function"]["arguments"])
            except ValueError:
                arguments = {"input": call["function"]["arguments"]}
            yield sse_event("content_block_start", {
                "type": "content_block_start", "index": index,
                "content_block": {"type": "tool_use", "id": call["id"],
                                  "name": call["function"]["name"], "input": {}},
            })
            yield sse_event("content_block_delta", {
                "type": "content_block_delta", "index": index,
                "delta": {"type": "input_json_delta",
                          "partial_json": json.dumps(arguments, ensure_ascii=False)},
            })
            yield sse_event("content_block_stop", {
                "type": "content_block_stop", "index": index})

        yield sse_event("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": _anthropic_stop_reason(calls),
                      "stop_sequence": None},
            "usage": {
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
            },
        })
        yield sse_event("message_stop", {"type": "message_stop"})

    return Response(stream_with_context(generate()), headers=sse_headers())


# --------------------------------------------------------------------------- #
# Legacy text completions
# --------------------------------------------------------------------------- #

@flask_app.route("/v1/completions", methods=["POST"])
def legacy_completions():
    options = oc.parse_completion_request(request_json())
    credentials = request_credentials()
    chat = get_client(credentials, options.get("session_key"))
    prompt, ref_ids = prepare_prompt(options, chat)
    flags = resolve_flags(options)
    completion_id = oc.new_id("cmpl")
    created = oc.now()
    echo = options["prompt"] if options.get("echo") else ""

    if not options["stream"]:
        content, prompt = complete_once(options, chat, flags)
        text, thought, _calls, usage, finish_reason = finalize(
            content, prompt, [], options["response_format"]
        )
        text = apply_stop(text, options.get("stop") or [])
        return jsonify(oc.text_network_objects(
            completion_id, options["model"], created, text, usage,
            finish_reason, echo_text=echo,
        ))

    events = start_worker(
        chat, prompt, flags, ref_ids, rebuild=lambda: _rebuild(chat, options)
    )

    def generate():
        text_parts = []
        content = None
        error = None
        while True:
            kind, payload = events.get()
            if kind == "__done__":
                break
            if kind in ("__api_error__", "__error__"):
                error = payload if isinstance(payload, oc.ApiError) else oc.ApiError(
                    str(payload), 502, type="upstream_error", code="upstream_failure"
                )
                break
            if kind == "__result__":
                content = payload
                continue
            if kind == "response":
                text_parts.append(payload)
                yield sse({
                    "id": completion_id, "object": "text_completion",
                    "created": created, "model": options["model"],
                    "choices": [{"text": payload, "index": 0, "logprobs": None,
                                 "finish_reason": None}],
                })

        if error is not None:
            yield sse(error.payload())
            yield sse("[DONE]")
            return

        content = content or {}
        prompt = content.get("prompt_used") or prompt
        text = content.get("response") or "".join(text_parts)
        text = apply_stop(text, options.get("stop") or [])
        usage = oc.build_usage(prompt, text, content.get("thought"),
                               content.get("token_usage"))
        yield sse({
            "id": completion_id, "object": "text_completion", "created": created,
            "model": options["model"],
            "choices": [{"text": "", "index": 0, "logprobs": None,
                         "finish_reason": "stop"}],
            "usage": usage,
        })
        yield sse("[DONE]")

    return Response(stream_with_context(generate()), headers=sse_headers())


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #

@flask_app.route("/v1/files", methods=["POST"])
def upload_file():
    credentials = request_credentials()
    upload = request.files.get("file")
    if upload is None:
        raise oc.ApiError(
            "Missing 'file' field in the multipart body.", 400, param="file"
        )
    data = upload.read()
    if not data:
        raise oc.ApiError("The uploaded file is empty.", 400, param="file")
    if len(data) > MAX_FILE_BYTES:
        raise oc.ApiError(
            f"The uploaded file is larger than the {MAX_FILE_BYTES} byte limit.",
            413, type="invalid_request_error", code="file_too_large",
        )

    name = upload.filename or "upload.bin"
    mime = upload.mimetype or sniff_mime(data, name)
    if upload.mimetype in (None, "", "application/octet-stream"):
        mime = sniff_mime(data, name)

    purpose = request.form.get("purpose") or "assistants"
    chat = get_client(credentials, None)
    result = chat.upload_file(data, name, mime)

    error = None
    # Always keep a local text rendering: it backs `/v1/files/<id>/content` and
    # lets the file still be used when the native upload is unavailable.
    text = extract_text(name, data, mime)
    if result.get("ok"):
        waited = chat.wait_for_files([result["file_id"]])
        if not waited.get("ok"):
            error = waited.get("error")
    else:
        error = result.get("error")

    if not result.get("ok") and not text:
        raise oc.ApiError(
            f"Could not store '{name}': {error}", 502,
            type="upstream_error", code="file_upload_failed",
        )

    record = FILES.create(
        name, data, mime=mime, purpose=purpose,
        upstream_id=result.get("file_id") if result.get("ok") else None,
        text=text, error=error,
    )
    return jsonify(public_file_object(record))


@flask_app.route("/v1/files", methods=["GET"])
def list_files():
    purpose = request.args.get("purpose")
    return jsonify({
        "object": "list",
        "data": [public_file_object(item) for item in FILES.list(purpose)],
    })


@flask_app.route("/v1/files/<file_id>", methods=["GET"])
def get_file(file_id):
    record = FILES.get(file_id)
    if record is None:
        raise oc.ApiError(
            f"Unknown file '{file_id}'.", 404, code="not_found"
        )
    return jsonify(public_file_object(record))


@flask_app.route("/v1/files/<file_id>/content", methods=["GET"])
def get_file_content(file_id):
    record = FILES.get(file_id)
    if record is None or not record.get("text"):
        raise oc.ApiError(
            f"No extracted text is stored for '{file_id}'.", 404, code="not_found"
        )
    return Response(record["text"], mimetype="text/plain; charset=utf-8")


@flask_app.route("/v1/files/<file_id>", methods=["DELETE"])
def delete_file(file_id):
    if not FILES.delete(file_id):
        raise oc.ApiError(f"Unknown file '{file_id}'.", 404, code="not_found")
    return jsonify({"id": file_id, "object": "file", "deleted": True})


# --------------------------------------------------------------------------- #
# Models / health / UI
# --------------------------------------------------------------------------- #

@flask_app.route("/v1/models", methods=["GET"])
def list_models():
    return jsonify({
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": 1704067200,
                "owned_by": "deepseek",
                "description": description,
            }
            for model_id, description in oc.MODEL_CATALOG
        ],
    })


@flask_app.route("/v1/models/<model_id>", methods=["GET"])
def get_model(model_id):
    for identifier, description in oc.MODEL_CATALOG:
        if identifier == model_id:
            return jsonify({
                "id": identifier,
                "object": "model",
                "created": 1704067200,
                "owned_by": "deepseek",
                "description": description,
            })
    raise oc.ApiError(f"Unknown model '{model_id}'.", 404, code="model_not_found")


@flask_app.route("/health", methods=["GET"])
def health():
    credentials = default_credentials()
    return jsonify({
        "status": "ok",
        "credentials": bool(credentials[0] and credentials[1]),
        "sessions": len(_SESSIONS),
        "files": len(FILES.list()),
    })


@flask_app.route("/readyz", methods=["GET"])
def readyz():
    credentials = default_credentials()
    ready = bool(credentials[0] and credentials[1])
    return jsonify({"status": "ready" if ready else "no_auth"}), (200 if ready else 503)


@flask_app.route("/v1/models/capabilities", methods=["GET"])
def model_capabilities():
    return jsonify({
        "object": "list",
        "data": [
            {
                "id": identifier,
                "description": description,
                "endpoints": [
                    "/v1/chat/completions", "/v1/responses", "/v1/messages",
                    "/v1/completions",
                ],
                "capabilities": {
                    "streaming": True,
                    "tools": True,
                    "parallel_tool_calls": False,
                    "structured_output": True,
                    "attachments": True,
                    "vision": True,
                    "reasoning": True,
                    "web_search": True,
                },
                "tool_mode": "prompt-emulated",
            }
            for identifier, description in oc.MODEL_CATALOG
        ],
    })


@flask_app.route("/", methods=["GET"])
@flask_app.route("/ui", methods=["GET"])
def index():
    try:
        return send_from_directory("templates", "index.html")
    except Exception:  # noqa: BLE001 - no UI in this deployment
        return jsonify({
            "service": "deepseek-web-openai-gateway",
            "endpoints": [
                "/v1/chat/completions", "/v1/responses", "/v1/messages",
                "/v1/completions", "/v1/files", "/v1/models",
            ],
        })


# --------------------------------------------------------------------------- #
# Errors / CORS
# --------------------------------------------------------------------------- #

@flask_app.errorhandler(oc.ApiError)
def handle_api_error(error):
    return jsonify(error.payload()), error.status


@flask_app.errorhandler(404)
def handle_not_found(error):  # noqa: ARG001
    return jsonify({
        "error": {
            "message": "Unknown endpoint.", "type": "invalid_request_error",
            "param": None, "code": "not_found",
        }
    }), 404


@flask_app.errorhandler(405)
def handle_method_not_allowed(error):  # noqa: ARG001
    return jsonify({
        "error": {
            "message": "Method not allowed.", "type": "invalid_request_error",
            "param": None, "code": "method_not_allowed",
        }
    }), 405


@flask_app.errorhandler(413)
def handle_too_large(error):  # noqa: ARG001
    return jsonify({
        "error": {
            "message": f"Request body is larger than the {MAX_BODY_BYTES} byte limit.",
            "type": "invalid_request_error", "param": None, "code": "payload_too_large",
        }
    }), 413


@flask_app.errorhandler(500)
def handle_internal(error):  # noqa: ARG001
    return jsonify({
        "error": {
            "message": "Internal server error.", "type": "server_error",
            "param": None, "code": "internal_error",
        }
    }), 500


@flask_app.after_request
def add_cors_headers(response):
    response.headers.setdefault(
        "Access-Control-Allow-Origin", os.environ.get("CORS_ORIGIN", "*")
    )
    response.headers.setdefault(
        "Access-Control-Allow-Headers",
        "Authorization, Content-Type, X-Api-Key, X-DeepSeek-Session-Id, "
        "X-DeepSeek-Token, Anthropic-Version, Anthropic-Beta, X-Agent-Session",
    )
    response.headers.setdefault(
        "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"
    )
    return response


@flask_app.before_request
def handle_preflight():
    if request.method == "OPTIONS":
        return Response(status=204)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="DeepSeek OpenAI-compatible server")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    credentials = default_credentials()
    if credentials[0] and credentials[1]:
        print("Credentials loaded from the environment or 'tokens' file.")
    else:
        print(
            "No default credentials found. Clients must send "
            "'Authorization: Bearer <ds_session_id>:<token>'."
        )
    print(f"Starting DeepSeek API server on {args.host}:{args.port}")
    flask_app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


# ASGI entry point: `uvicorn server:app` (`server:flask_app` is the WSGI app).
app = ASGIApp(flask_app)


if __name__ == "__main__":
    main()
