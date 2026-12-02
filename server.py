#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
DeepSeek API Server - OpenAI-compatible server for DeepSeek

Endpoints:
    POST /v1/chat/completions   OpenAI chat completions (stream + non-stream)
    GET  /v1/models             Model list
    GET  /health                Liveness probe

Streaming is driven by the client's `on_event` callback, so no stdout capture
is involved: `think` events become `reasoning_content` deltas and `response`
events become `content` deltas.
'''

import argparse
import json
import os
import queue
import threading
import time

from flask import Flask, Response, jsonify, request, stream_with_context

from DeepSeekAPI import DeepSeekChat, resolve_model_config

app = Flask(__name__)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_MODEL = "deepseek-flash"
MAX_SESSIONS = 32
_SESSIONS = {}
_SESSIONS_LOCK = threading.Lock()
_SESSIONS_ORDER = []


def get_tokens():
    if os.path.exists("tokens"):
        with open("tokens") as f:
            lines = [line.strip() for line in f.read().strip().split("\n") if line.strip()]
            if len(lines) >= 2:
                return lines[0], lines[1]
    ds_session_id = os.environ.get("DS_SESSION_ID")
    authorization_token = os.environ.get("AUTHORIZATION_TOKEN")
    if ds_session_id and authorization_token:
        return ds_session_id, authorization_token
    raise ValueError(
        "Tokens not found. Set DS_SESSION_ID and AUTHORIZATION_TOKEN or create 'tokens' file."
    )


DS_SESSION_ID, AUTHORIZATION_TOKEN = get_tokens()


def get_model_config(model: str, thinking=None, reasoning_effort=None):
    '''Map an OpenAI-compatible model name to DeepSeek web flags.'''
    return resolve_model_config(
        model,
        thinking_enabled=thinking,
        reasoning_effort=reasoning_effort,
    )


def get_client(client_key=None):
    '''Return a DeepSeekChat, reusing one per client session for continuity.'''
    if not client_key:
        return DeepSeekChat(DS_SESSION_ID, AUTHORIZATION_TOKEN)
    with _SESSIONS_LOCK:
        chat = _SESSIONS.get(client_key)
        if chat is not None:
            return chat
        if len(_SESSIONS) >= MAX_SESSIONS:
            oldest = _SESSIONS_ORDER.pop(0)
            _SESSIONS.pop(oldest, None)
        chat = DeepSeekChat(DS_SESSION_ID, AUTHORIZATION_TOKEN)
        _SESSIONS[client_key] = chat
        _SESSIONS_ORDER.append(client_key)
        return chat


def message_text(message):
    '''Extract plain text from an OpenAI message (string or content parts).'''
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def last_prompt(messages):
    for message in reversed(messages or []):
        if message.get("role") in ("user", "system"):
            text = message_text(message)
            if text:
                return text
    return ""


def send_options(data):
    '''Resolve request parameters into (model, model_type, thinking, effort).'''
    model = data.get("model") or DEFAULT_MODEL

    thinking = data.get("thinking")
    if isinstance(thinking, dict) or isinstance(thinking, bool):
        pass
    else:
        thinking = None

    # Accept both the nested object and the boolean shorthand.
    thinking_enabled = data.get("thinking_enabled")
    if isinstance(thinking, dict) and "type" in thinking:
        thinking_enabled = thinking.get("type") == "enabled"
    elif isinstance(thinking, bool):
        thinking_enabled = thinking

    reasoning_effort = data.get("reasoning_effort")
    if reasoning_effort is None and isinstance(data.get("reasoning"), dict):
        reasoning_effort = data["reasoning"].get("effort")

    model_type, thinking_enabled, effort = get_model_config(
        model, thinking_enabled, reasoning_effort
    )
    search_enabled = bool(data.get("search_enabled", False))
    return model, model_type, thinking_enabled, effort, search_enabled


def make_chunk(completion_id, model, created, delta, finish_reason=None):
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def usage_from(result):
    content = result.get("content") or {}
    tokens = content.get("token_usage")
    if not isinstance(tokens, int):
        return None
    return {
        "prompt_tokens": 0,
        "completion_tokens": tokens,
        "total_tokens": tokens,
    }


def error_response(message, status=502):
    return jsonify({"error": {"message": message, "type": "deepseek_error"}}), status


# --------------------------------------------------------------------------- #
# Non-streaming
# --------------------------------------------------------------------------- #

def chat_non_streaming(messages, model, model_type, thinking_enabled, effort,
                       search_enabled, client_key):
    prompt = last_prompt(messages)
    if not prompt:
        return error_response("No user message content provided.", 400)

    think_parts, response_parts, citations = [], [], {}

    def on_event(kind, payload):
        if kind == "think":
            think_parts.append(payload)
        elif kind == "response":
            response_parts.append(payload)
        elif kind == "citation":
            citations[payload.get("cite_index")] = payload

    chat = get_client(client_key)
    result = chat.send_message(
        prompt,
        printing=False,
        thinking_enabled=thinking_enabled,
        search_enabled=search_enabled,
        model_type=model_type,
        reasoning_effort=effort,
        on_event=on_event,
    )

    if not result.get("ok"):
        return error_response(result.get("content", "DeepSeek request failed."))

    content = result.get("content") or {}
    text = content.get("response") if isinstance(content, dict) else ""
    if not text:
        text = "".join(response_parts)
    thought = content.get("thought") if isinstance(content, dict) else ""
    if not thought:
        thought = "".join(think_parts)

    message = {"role": "assistant", "content": text}
    if thought:
        message["reasoning_content"] = thought

    usage = usage_from(result) or {
        "prompt_tokens": 0,
        "completion_tokens": len(text.split()),
        "total_tokens": len(text.split()),
    }

    return jsonify({
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "stop",
        }],
        "usage": usage,
    })


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #

def chat_streaming(messages, model, model_type, thinking_enabled, effort,
                   search_enabled, client_key):
    prompt = last_prompt(messages)
    if not prompt:
        return error_response("No user message content provided.", 400)

    completion_id = f"chatcmpl-{int(time.time() * 1000)}"
    created = int(time.time())
    events = queue.Queue()

    def worker():
        try:
            chat = get_client(client_key)
            result = chat.send_message(
                prompt,
                printing=False,
                thinking_enabled=thinking_enabled,
                search_enabled=search_enabled,
                model_type=model_type,
                reasoning_effort=effort,
                on_event=lambda kind, payload: events.put((kind, payload)),
            )
            events.put(("__result__", result))
        except Exception as exc:  # noqa: BLE001 - surface to the HTTP client
            events.put(("__error__", str(exc)))
        finally:
            events.put(("__done__", None))

    threading.Thread(target=worker, daemon=True).start()

    def generate():
        final_usage = None
        yield "data: " + json.dumps(
            make_chunk(completion_id, model, created, {"role": "assistant", "content": ""})
        ) + "\n\n"

        while True:
            kind, payload = events.get()
            if kind == "__done__":
                break
            if kind == "__error__":
                yield "data: " + json.dumps({"error": payload}) + "\n\n"
                break
            if kind == "__result__":
                result = payload or {}
                if not result.get("ok"):
                    yield "data: " + json.dumps(
                        {"error": result.get("content", "DeepSeek request failed.")}
                    ) + "\n\n"
                    final_usage = None
                else:
                    final_usage = usage_from(result)
                continue
            if kind == "think":
                delta = {"reasoning_content": payload}
            elif kind == "response":
                delta = {"content": payload}
            else:
                continue  # mode markers, status, citations, search snippets
            yield "data: " + json.dumps(
                make_chunk(completion_id, model, created, delta)
            ) + "\n\n"

        yield "data: " + json.dumps(
            make_chunk(completion_id, model, created, {}, finish_reason="stop")
        ) + "\n\n"
        if final_usage:
            yield "data: " + json.dumps({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": final_usage,
            }) + "\n\n"
        yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error_response("Request body must be a JSON object.", 400)

    messages = data.get("messages", [])
    if not isinstance(messages, list) or not messages:
        return error_response("'messages' must be a non-empty array.", 400)

    model, model_type, thinking_enabled, effort, search_enabled = send_options(data)
    stream = bool(data.get("stream", False))
    client_key = data.get("session_id") or data.get("user")

    if stream:
        return chat_streaming(
            messages, model, model_type, thinking_enabled, effort,
            search_enabled, client_key,
        )
    return chat_non_streaming(
        messages, model, model_type, thinking_enabled, effort,
        search_enabled, client_key,
    )


MODELS = (
    ("deepseek-flash", "DeepSeek V4.1 Flash - fast replies, thinking off"),
    ("deepseek-flash-think", "DeepSeek V4.1 Flash - reasoning / DeepThink"),
    ("deepseek-v4-pro", "DeepSeek V4 Pro - expert model, thinking off"),
    ("deepseek-v4-pro-think", "DeepSeek V4 Pro - expert model with reasoning"),
    ("deepseek-chat", "Legacy alias for deepseek-flash"),
    ("deepseek-reasoner", "Legacy alias for deepseek-flash with reasoning"),
)


@app.route("/v1/models", methods=["GET"])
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
            for model_id, description in MODELS
        ],
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepSeek API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    args = parser.parse_args()

    print(f"Starting DeepSeek API Server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port)
