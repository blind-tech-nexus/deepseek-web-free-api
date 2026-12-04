#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
DeepSeek API - Provides an unofficial API for DeepSeek by reverse-engineering its web interface.
Copyright (C) 2025 smkttl

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
'''

import json
import os
import threading
import time
from traceback import format_exc as backtrace

import requests

# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

BASE_URL = "https://chat.deepseek.com"

SESSION_CREATE_PATH = "/api/v0/chat_session/create"
POW_CHALLENGE_PATH = "/api/v0/chat/create_pow_challenge"
COMPLETION_PATH = "/api/v0/chat/completion"
FILE_UPLOAD_PATH = "/api/v0/file/upload_file"
FILE_FETCH_PATH = "/api/v0/file/fetch_files"

# File parsing states reported by `/file/fetch_files`.
FILE_PENDING_STATUSES = frozenset({"PENDING", "PARSING", "PROCESSING", "UPLOADING"})
FILE_SUCCESS_STATUSES = frozenset({"SUCCESS", "SUCCEEDED", "FINISHED", "COMPLETED"})
FILE_FAILURE_STATUSES = frozenset(
    {
        "FAILED", "ERROR", "CONTENT_FILTER", "CONTENT_TOO_LONG", "CANCELLED",
        "CONTENT_EMPTY", "_CUSTOM_SYSTEM_ERROR_FAIL", "_CUSTOM_FROM_SHARE",
    }
)

# The web app's mode pill, sent as `model_type` in the completion body.
#   "default" -> DeepSeek V4.1 Flash (Instant / fast model)
#   "expert"  -> DeepSeek V4 Pro     (Expert / stronger model)
MODEL_TYPE_DEFAULT = "default"
MODEL_TYPE_EXPERT = "expert"

MODEL_TYPE_ALIASES = {
    # fast / flash family
    "default": MODEL_TYPE_DEFAULT,
    "instant": MODEL_TYPE_DEFAULT,
    "flash": MODEL_TYPE_DEFAULT,
    "deepseek-flash": MODEL_TYPE_DEFAULT,
    "deepseek-v4-flash": MODEL_TYPE_DEFAULT,
    "deepseek-v4.1-flash": MODEL_TYPE_DEFAULT,
    "deepseek-v4.1-flash-1017": MODEL_TYPE_DEFAULT,
    "v4-flash": MODEL_TYPE_DEFAULT,
    "v4.1-flash": MODEL_TYPE_DEFAULT,
    # expert / pro family
    "expert": MODEL_TYPE_EXPERT,
    "pro": MODEL_TYPE_EXPERT,
    "deepseek-pro": MODEL_TYPE_EXPERT,
    "deepseek-expert": MODEL_TYPE_EXPERT,
    "deepseek-v4": MODEL_TYPE_EXPERT,
    "deepseek-v4-pro": MODEL_TYPE_EXPERT,
    "v4-pro": MODEL_TYPE_EXPERT,
}

# Substrings that mark a model name as a reasoning configuration.
REASONING_MODEL_HINTS = (
    "think", "reason", "reasoner", "-r1", "-r4", "r1-", "r4-", "deepseek-r",
)

# Reasoning effort values accepted by the V4.x API surface. Values are mapped
# the same way the official API maps them.
REASONING_EFFORT_ALIASES = {
    "none": "none",
    "off": "none",
    "disabled": "none",
    "false": "none",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "high",
    "max": "max",
    "ultra": "max",
}
REASONING_EFFORT_DEFAULT = "high"

# Stream fragment / generate modes.
GENERATE_MODE_THINK = "THINK"
GENERATE_MODE_RESPONSE = "RESPONSE"
GENERATE_MODE_SEARCH = "SEARCH"
GENERATE_MODE_TIP = "TIP"

KNOWN_GENERATE_MODES = frozenset(
    {GENERATE_MODE_THINK, GENERATE_MODE_RESPONSE, GENERATE_MODE_SEARCH, GENERATE_MODE_TIP}
)

# Path suffixes inside DeepSeek's patch frames that carry payload we want to walk.
WALKABLE_PATCH_SUFFIXES = frozenset(
    {"response", "content", "fragment", "fragments", "results", "text"}
)

# DeepSeek's gateway intermittently rejects a freshly issued proof with
# `40300 MISSING_HEADER` ("请求未携带验证信息"); the next challenge is accepted, so
# completion and upload retry with a new proof instead of failing the request.
POW_RETRY_ATTEMPTS = 3
POW_RETRY_BACKOFF = 0.8
POW_REJECTION_MARKERS = ("MISSING_HEADER", "40300", "请求未携带验证信息")
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def is_pow_rejection(body):
    '''True when an upstream body means the PoW proof was not accepted.'''
    return isinstance(body, str) and any(marker in body for marker in POW_REJECTION_MARKERS)


# Path suffixes we know about but deliberately ignore.
IGNORED_PATCH_SUFFIXES = frozenset(
    {
        "has_pending_fragment", "conversation_mode", "quasi_status",
        "updated_at", "inserted_at", "ban_edit", "ban_regenerate",
        "feedback", "incomplete_message", "files", "file_ids",
    }
)


# --------------------------------------------------------------------------- #
# Model / reasoning configuration helpers
# --------------------------------------------------------------------------- #

def normalize_model_type(model_type):
    '''Map any accepted model spelling onto a web `model_type` value.'''
    if model_type is None:
        return MODEL_TYPE_DEFAULT
    if not isinstance(model_type, str):
        raise ValueError("model_type must be a string.")
    key = model_type.strip().lower()
    if not key:
        return MODEL_TYPE_DEFAULT
    if key in MODEL_TYPE_ALIASES:
        return MODEL_TYPE_ALIASES[key]
    if "pro" in key or "expert" in key:
        return MODEL_TYPE_EXPERT
    return MODEL_TYPE_DEFAULT


def normalize_reasoning_effort(reasoning_effort):
    '''Normalise a reasoning effort value; returns None when not supplied.'''
    if reasoning_effort is None:
        return None
    if isinstance(reasoning_effort, bool):
        return None if reasoning_effort is False else REASONING_EFFORT_DEFAULT
    key = str(reasoning_effort).strip().lower()
    if not key:
        return None
    if key not in REASONING_EFFORT_ALIASES:
        raise ValueError(
            "reasoning_effort must be one of: none, low, high, max "
            "(minimal/medium/xhigh/ultra are accepted aliases)."
        )
    return REASONING_EFFORT_ALIASES[key]


def resolve_model_config(model=None, thinking_enabled=None, reasoning_effort=None):
    '''Resolve an OpenAI-style model name + thinking config into web flags.

    Returns `(model_type, thinking_enabled, reasoning_effort)`.
    '''
    name = model if isinstance(model, str) else MODEL_TYPE_DEFAULT
    key = name.strip().lower()
    model_type = normalize_model_type(key)

    effort = normalize_reasoning_effort(reasoning_effort)

    if thinking_enabled is None:
        if effort is not None:
            thinking_enabled = effort != "none"
        else:
            thinking_enabled = any(hint in key for hint in REASONING_MODEL_HINTS)
    else:
        thinking_enabled = bool(thinking_enabled)

    if not thinking_enabled:
        # A disabled thinking mode is authoritative: drop any effort request.
        effort = None
    elif effort is None and thinking_enabled:
        effort = None  # keep the payload unchanged for plain DeepThink toggles

    return model_type, thinking_enabled, effort


# --------------------------------------------------------------------------- #
# Response-envelope helpers
# --------------------------------------------------------------------------- #

def deep_get(mapping, *path, default=None):
    '''Safe nested lookup across dicts/lists.'''
    current = mapping
    for key in path:
        if isinstance(current, dict):
            if key not in current:
                return default
            current = current[key]
        elif isinstance(current, (list, tuple)):
            if not isinstance(key, int) or not (-len(current) <= key < len(current)):
                return default
            current = current[key]
        else:
            return default
    return current


def find_first(obj, predicate, max_depth=12):
    '''Breadth-first search for the first value accepted by `predicate`.'''
    queue = [(obj, 0)]
    seen = 0
    while queue and seen < 5000:
        node, depth = queue.pop(0)
        seen += 1
        if predicate(node):
            return node
        if depth >= max_depth:
            continue
        if isinstance(node, dict):
            queue.extend((value, depth + 1) for value in node.values())
        elif isinstance(node, (list, tuple)):
            queue.extend((value, depth + 1) for value in node)
    return None


# Ordered candidate paths for the chat session id. DeepSeek has moved this
# value around several times, so every known location is attempted.
SESSION_ID_PATHS = (
    ("data", "biz_data", "chat_session", "id"),
    ("data", "biz_data", "id"),
    ("data", "id"),
    ("data", "biz_data", "chat_session_id"),
    ("data", "biz_data", "session_id"),
    ("data", "biz_data", "chat_session", "chat_session_id"),
    ("data", "chat_session", "id"),
    ("biz_data", "chat_session", "id"),
    ("biz_data", "id"),
    ("chat_session", "id"),
    ("id",),
)


def _valid_id(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    return isinstance(value, str) and bool(value.strip())


def extract_chat_session_id(result):
    '''Extract the chat session id from a session/create response.

    DeepSeek now nests it at `data.biz_data.chat_session.id`, but older and
    newer builds have used `data.biz_data.id` and `data.id`. We therefore walk
    a list of candidate paths and then fall back to a deep scan, so a server
    side reshuffle never raises a hard KeyError.
    '''
    if not isinstance(result, dict):
        return None

    for path in SESSION_ID_PATHS:
        value = deep_get(result, *path)
        if _valid_id(value):
            return value.strip() if isinstance(value, str) else str(value)

    # Fallback 1: any chat_session mapping that also carries an id.
    chat_session = find_first(
        result,
        lambda node: isinstance(node, dict)
        and _valid_id(node.get("id"))
        and any(k in node for k in ("title", "updated_at", "inserted_at")),
    )
    if isinstance(chat_session, dict) and _valid_id(chat_session.get("id")):
        value = chat_session["id"]
        return value.strip() if isinstance(value, str) else str(value)

    # Fallback 2: the first id-looking string inside the biz_data payload.
    biz_data = deep_get(result, "data", "biz_data", default=None)
    if biz_data is None:
        biz_data = deep_get(result, "data", default=None)

    candidate = find_first(
        biz_data,
        lambda node: isinstance(node, dict)
        and _valid_id(node.get("id"))
        and isinstance(node.get("id"), str)
        and len(node["id"]) >= 8,
    )
    if isinstance(candidate, dict):
        return str(candidate["id"]).strip()

    # Fallback 3: the envelope itself may be the session object.
    for key in ("chat_session_id", "session_id"):
        value = deep_get(result, "data", "biz_data", key) or deep_get(result, "data", key)
        if _valid_id(value):
            return value.strip() if isinstance(value, str) else str(value)

    return None


def unwrap_envelope(result):
    '''Return `(ok, biz_data, error_message)` for a DeepSeek JSON envelope.'''
    if not isinstance(result, dict):
        return False, None, "Unexpected response payload."
    code = result.get("code")
    if code not in (0, None):
        return False, None, result.get("msg") or f"DeepSeek API error (code={code})."
    biz_data = deep_get(result, "data", "biz_data", default=None)
    if biz_data is None:
        biz_data = deep_get(result, "data", default=None)
    if biz_data is None:
        return False, None, result.get("msg") or "Unexpected response shape."
    return True, biz_data, None


# --------------------------------------------------------------------------- #
# Stream parser
# --------------------------------------------------------------------------- #

class DeepSeekStreamParser:
    '''Incremental parser for chat.deepseek.com's `text/event-stream` payloads.

    DeepSeek's modern stream omits the introductory setup packet. The first
    thing we usually see is either a snapshot frame (`{"v": {...}}`) or a raw
    string chunk. When a raw string arrives while `generate_mode` is empty or
    unrecognised, we default it to RESPONSE so text is never dropped.
    '''

    def __init__(self, emit=None):
        self.emit = emit or (lambda kind, payload: None)
        self.event = "update_session"
        self.generate_mode = ""
        self.think = ""
        self.respond = ""
        self.tip = ""
        self.search = ""
        self.status = None
        self.parent_id = None
        self.message_id = None
        self.request_message_id = None
        self.response_message_id = None
        self.token_usage = None
        self.thinktime = 0
        self.title = ""
        self.citation = {}
        self.error = None
        self.unparsed = []

    # -- line oriented ----------------------------------------------------- #

    def feed_line(self, line):
        '''Consume one physical line from the SSE stream (bytes or str).'''
        if not line:
            return
        if isinstance(line, (bytes, bytearray)):
            line = line.decode("utf-8", "replace")
        line = line.rstrip("\r")
        if not line.strip():
            return

        if line.startswith("data:"):
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                return
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                self.unparsed.append(payload)
                return
            self._dispatch_frame(data, line)
            return

        if line.startswith("event:"):
            self.event = line[6:].strip() or self.event
            return

        if line.startswith(":") or line.startswith("id:") or line.startswith("retry:"):
            return  # SSE comment / control fields

        # Some builds omit the `data:` prefix entirely.
        stripped = line.strip()
        if stripped[:1] in ("{", "["):
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError:
                self.unparsed.append(stripped)
                return
            self._dispatch_frame(data, line)
            return

        self.unparsed.append(stripped)

    def _dispatch_frame(self, data, line):
        event = (self.event or "").lower()

        if event in ("finish", "close"):
            return

        if event == "title":
            if isinstance(data, dict) and isinstance(data.get("content"), str):
                self.title = data["content"]
            elif isinstance(data, str):
                self.title = data
            return

        if event == "ready":
            if isinstance(data, dict):
                self.request_message_id = data.get("request_message_id", self.request_message_id)
                self.response_message_id = data.get("response_message_id", self.response_message_id)
            return

        # update_session, unknown events, and modern headerless streams.
        self.parse_payload(data, line)

    # -- payload oriented -------------------------------------------------- #

    def parse_payload(self, data, line=""):
        if data is None or isinstance(data, bool):
            return

        if isinstance(data, str):
            self._append_text(data)
            return

        if isinstance(data, (list, tuple)):
            for item in data:
                self.parse_payload(item, line)
            return

        if not isinstance(data, dict):
            self.unparsed.append({"line": line, "data": repr(data)})
            return

        if not data:
            return  # empty keep-alive / terminator frame

        # Patch frames: {"p": "response/fragments/-1/content", "o": "APPEND", "v": "..."}
        path = data.get("p")
        if isinstance(path, str):
            self._parse_patch(path, data.get("v"), line)
            return

        # Snapshot frames.
        if set(data.keys()) == {"v"}:
            self.parse_payload(data["v"], line)
            return
        if "v" in data and set(data.keys()) <= {"v", "o"}:
            self.parse_payload(data["v"], line)
            return
        if set(data.keys()) == {"response"}:
            self.parse_payload(data["response"], line)
            return

        # Fragment descriptors: {"type": "THINK"|"RESPONSE", "content": "..."}
        if isinstance(data.get("type"), str) and data["type"].strip():
            fragment_type = data["type"].strip().upper()
            if fragment_type in ("ERROR", "ERR"):
                # DeepSeek reports model-side failures (content too long, quota,
                # ...) as a stream frame, not an HTTP status.
                message = data.get("content") or data.get("msg") or "DeepSeek returned an error."
                self.error = str(message)
                self.emit("error", self.error)
                return
            self._set_mode(data["type"])
            for key in ("content", "text"):
                if isinstance(data.get(key), str):
                    self._append_text(data[key])
            if isinstance(data.get("fragments"), list):
                self.parse_payload(data["fragments"], line)
            return

        # Modern streams omit the `event: ready` header and send this frame bare.
        if "request_message_id" in data or "response_message_id" in data:
            self.request_message_id = data.get("request_message_id", self.request_message_id)
            self.response_message_id = data.get("response_message_id", self.response_message_id)
            if set(data.keys()) <= {"request_message_id", "response_message_id"}:
                return

        if "message_id" in data or "parent_id" in data:
            self.parent_id = data.get("parent_id", self.parent_id)
            self.message_id = data.get("message_id", self.message_id)

        if isinstance(data.get("response"), (dict, list)):
            self.parse_payload(data["response"], line)
            return
        if isinstance(data.get("fragments"), (list, tuple)):
            self.parse_payload(data["fragments"], line)
            return
        if isinstance(data.get("content"), str):
            self._append_text(data["content"])
            return
        if self.generate_mode == GENERATE_MODE_SEARCH and "url" in data:
            self._add_citation(data)
            return
        if self.generate_mode == GENERATE_MODE_SEARCH and isinstance(data.get("results"), (list, tuple)):
            self.parse_payload(data["results"], line)
            return

        if "accumulated_token_usage" in data:
            self.token_usage = data.get("accumulated_token_usage") or self.token_usage
            if set(data.keys()) <= {"accumulated_token_usage"}:
                return

        # Known-but-uninteresting metadata, silently accepted.
        if set(data.keys()) & {"updated_at", "inserted_at", "status", "quasi_status",
                               "has_pending_fragment", "conversation_mode"}:
            for key in ("accumulated_token_usage",):
                if key in data and data[key] is not None:
                    self.token_usage = data[key]
            if isinstance(data.get("status"), str):
                self.status = data["status"]
            return

        self.unparsed.append({"line": line, "data": json.dumps(data, separators=(",", ":"), ensure_ascii=False)})

    def _parse_patch(self, path, value, line=""):
        tail = path.rsplit("/", 1)[-1]

        if tail in WALKABLE_PATCH_SUFFIXES:
            self.parse_payload(value, line)
        elif tail.isdigit() or tail in ("-1", "0"):
            # Indexed fragment path such as `response/fragments/-1`
            self.parse_payload(value, line)
        elif tail == "status":
            if isinstance(value, str):
                self.status = value
                self.emit("status", value)
        elif tail == "accumulated_token_usage":
            self.token_usage = value
        elif tail == "elapsed_secs":
            try:
                self.thinktime = float(value)
            except (TypeError, ValueError):
                pass
        elif tail == "title":
            if isinstance(value, str):
                self.title = value
        elif tail == "thinking_content" or tail == "thinking":
            self.parse_payload(value, line)
        elif tail in IGNORED_PATCH_SUFFIXES:
            return
        else:
            # Unknown path: remember it instead of exploding a live stream.
            self.unparsed.append({"p": path, "v": value})

    # -- state mutation ---------------------------------------------------- #

    def _set_mode(self, raw):
        mode = str(raw).strip().upper()
        if not mode or mode == self.generate_mode:
            return
        self.generate_mode = mode
        self.emit("mode", mode)

    def _append_text(self, text):
        if not text:
            return
        mode = self.generate_mode
        if mode not in KNOWN_GENERATE_MODES:
            # Modern streams send bare chunks with no introductory setup.
            mode = GENERATE_MODE_RESPONSE
            self.generate_mode = mode

        if mode == GENERATE_MODE_THINK:
            self.think += text
            self.emit("think", text)
        elif mode == GENERATE_MODE_RESPONSE:
            self.respond += text
            self.emit("response", text)
        elif mode == GENERATE_MODE_TIP:
            self.tip += text
            self.emit("tip", text)
        else:
            self.search += text
            self.emit("search", text)

    def _add_citation(self, data):
        index = data.get("cite_index")
        self.citation[index] = data
        self.emit("citation", data)


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #

class DeepSeekChat:
    '''Minimal client for DeepSeek's internal web API.'''

    def __init__(self, ds_session_id, authorization_token, base_url=None, timeout=60,
                 pow_retries=POW_RETRY_ATTEMPTS):
        self.session = requests.Session()
        self.base_url = (
            base_url or os.environ.get("DEEPSEEK_BASE_URL") or BASE_URL
        ).rstrip("/")
        self.session.cookies.set("ds_session_id", ds_session_id)
        token = str(authorization_token or "").strip()
        if token.lower().startswith("bearer "):
            # Browsers show the header value as "Bearer <token>"; the web client
            # sends the token alone, so both spellings are accepted.
            token = token[7:].strip()
        self.authorization = token
        self.timeout = timeout
        self.pow_retries = max(1, int(pow_retries or 1))
        self.headers = {
            "accept": "*/*",
            "accept-language": "zh-CN,zh;q=0.9,fr;q=0.8",
            "authorization": self.authorization,
            "content-type": "application/json",
            "priority": "u=1, i",
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
            "x-app-version": "20241129.1",
            "x-client-locale": "zh_CN",
            "x-client-platform": "web",
            "x-client-version": "1.5.0",
            "x-debug-lite-model-channel": "prod",
            "x-debug-model-channel": "prod",
            "user-agent": "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/142.0",
        }
        self.chat_session_id = None
        self.parent_message_id = None
        self.last_error = None
        # One DeepSeek chat answers one prompt at a time; the gateway pools
        # clients across threads, so requests are serialised per client.
        self._lock = threading.RLock()

    def reset_session(self):
        '''Forget the remote chat so the next call starts a fresh one.'''
        with self._lock:
            self.chat_session_id = None
            self.parent_message_id = None

    # -- protocol steps ---------------------------------------------------- #

    def _post_json(self, path, payload, headers=None):
        response = self.session.post(
            f"{self.base_url}{path}",
            headers=headers or self.headers,
            data=json.dumps(payload),
            timeout=self.timeout,
        )
        if response.status_code != 200:
            self.last_error = f"HTTP {response.status_code}: {getattr(response, 'text', '')}"[:500]
            return None
        try:
            return response.json()
        except ValueError:
            self.last_error = "Server returned a non-JSON response."
            return None

    def _session_headers(self):
        headers = self.headers.copy()
        if self.chat_session_id:
            headers["referer"] = f"{self.base_url}/a/chat/s/{self.chat_session_id}"
        return headers

    def create_chat_session(self):
        '''Create a chat session and store its id on the instance.'''
        for body in ({}, {"character_id": None}):
            result = self._post_json(SESSION_CREATE_PATH, body, self.headers)
            if result is None:
                continue
            ok, biz_data, error = unwrap_envelope(result)
            session_id = extract_chat_session_id(result)
            if session_id:
                self.chat_session_id = session_id
                self.last_error = None
                return True
            self.last_error = error or f"No chat_session id in response: {repr(result)[:500]}"
        return False

    def create_pow_challenge(self, target_path=COMPLETION_PATH):
        data = {"target_path": target_path}
        result = self._post_json(POW_CHALLENGE_PATH, data, self._session_headers())
        if result is None:
            return None
        ok, biz_data, error = unwrap_envelope(result)
        if not ok:
            self.last_error = error
            return None
        challenge = None
        if isinstance(biz_data, dict):
            challenge = biz_data.get("challenge")
        if challenge is None:
            challenge = find_first(
                result,
                lambda node: isinstance(node, dict)
                and "algorithm" in node
                and "challenge" in node
                and "salt" in node,
            )
        if not isinstance(challenge, dict):
            self.last_error = "PoW challenge missing from server response."
            return None
        challenge.setdefault("target_path", target_path)
        return challenge

    def fresh_pow_proof(self, target_path=COMPLETION_PATH):
        '''Fetch a challenge and solve it.

        Returns `(proof, error)`; `proof` is the base64 value for the
        `x-ds-pow-response` header.
        '''
        challenge_data = self.create_pow_challenge(target_path)
        if not challenge_data:
            return None, f"Can't create PoW challenge. {self.last_error or ''}".strip()
        solved, proof = self.solve_pow_challenge(challenge_data)
        if not solved:
            return None, "Can't solve PoW challenge."
        return proof, None

    def solve_pow_challenge(self, challenge_data):
        try:
            from .DeepSeekWASM import solve_wasm
            algorithm = challenge_data["algorithm"]
            challenge = challenge_data["challenge"]
            salt = challenge_data["salt"]
            expire_at = challenge_data["expire_at"]
            difficulty = challenge_data["difficulty"]
            signature = challenge_data["signature"]
            target_path = challenge_data.get("target_path", COMPLETION_PATH)
            value, pow_response = solve_wasm(
                algorithm, challenge, salt, expire_at, difficulty, signature, target_path
            )
            if value:
                return True, pow_response
            return False, ""
        except ImportError:
            raise
        except Exception:
            self.last_error = backtrace()
            return False, ""

    # -- attachments ------------------------------------------------------- #

    def upload_file(self, file_bytes, filename, mime_type=None, timeout=None):
        with self._lock:
            return self._upload_file_locked(file_bytes, filename, mime_type, timeout)

    def _upload_file_locked(self, file_bytes, filename, mime_type=None, timeout=None):
        '''Upload an image or document to the web file endpoint.

        Returns `{"ok": True, "file_id": str, "file": dict}` or
        `{"ok": False, "error": str}`. The returned id is what the completion
        endpoint expects in `ref_file_ids`.
        '''
        if not isinstance(file_bytes, (bytes, bytearray)) or not file_bytes:
            return {"ok": False, "error": "Empty file payload."}

        files = {
            "file": (
                filename or "upload.bin",
                bytes(file_bytes),
                mime_type or "application/octet-stream",
            )
        }

        response = None
        attempts = self.pow_retries
        for attempt in range(1, attempts + 1):
            pow_response, failure = self.fresh_pow_proof(FILE_UPLOAD_PATH)
            if pow_response is None:
                if attempt < attempts:
                    time.sleep(POW_RETRY_BACKOFF * attempt)
                    continue
                return {"ok": False, "error": f"Upload failed: {failure}"}

            # `requests` owns the multipart Content-Type; sending the JSON one or
            # a stale PoW header corrupts the upload.
            headers = {
                key: value
                for key, value in self._session_headers().items()
                if key.lower() not in ("content-type", "x-ds-pow-response")
            }
            headers["x-ds-pow-response"] = pow_response
            headers["accept"] = "*/*"

            try:
                response = self.session.post(
                    f"{self.base_url}{FILE_UPLOAD_PATH}",
                    headers=headers,
                    files=files,
                    timeout=timeout or max(self.timeout, 180),
                )
            except requests.RequestException as exc:
                self.last_error = str(exc)
                if attempt < attempts:
                    time.sleep(POW_RETRY_BACKOFF * attempt)
                    continue
                return {"ok": False, "error": f"Upload failed: {exc}"}

            if response.status_code == 200:
                break

            self.last_error = f"HTTP {response.status_code}: " + str(
                getattr(response, "text", "")
            )[:500]
            retryable = (
                response.status_code in RETRYABLE_STATUS_CODES
                or is_pow_rejection(self.last_error)
            )
            if retryable and attempt < attempts:
                time.sleep(POW_RETRY_BACKOFF * attempt)
                continue
            return {"ok": False, "error": self.last_error}

        try:
            payload = response.json()
        except ValueError:
            return {"ok": False, "error": "Server returned a non-JSON upload response."}

        ok, biz_data, error = unwrap_envelope(payload)
        if not ok or not isinstance(biz_data, dict):
            return {"ok": False, "error": error or "Unexpected upload response."}
        file_id = biz_data.get("id") or biz_data.get("file_id")
        if not _valid_id(file_id):
            return {"ok": False, "error": "No file id in the upload response."}
        self.last_error = None
        return {"ok": True, "file_id": str(file_id), "file": biz_data}

    def fetch_files(self, file_ids):
        with self._lock:
            return self._fetch_files_locked(file_ids)

    def _fetch_files_locked(self, file_ids):
        '''Return the parse state of previously uploaded files.'''
        ids = [str(item) for item in (file_ids or []) if item]
        if not ids:
            return {"ok": True, "files": []}
        try:
            response = self.session.get(
                f"{self.base_url}{FILE_FETCH_PATH}",
                headers=self._session_headers(),
                params={"file_ids": ",".join(ids)},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            return {"ok": False, "error": str(exc)}
        if response.status_code != 200:
            return {
                "ok": False,
                "error": f"HTTP {response.status_code}: " + str(getattr(response, "text", ""))[:500],
            }
        try:
            payload = response.json()
        except ValueError:
            return {"ok": False, "error": "Server returned a non-JSON file response."}
        ok, biz_data, error = unwrap_envelope(payload)
        if not ok:
            return {"ok": False, "error": error}
        files = deep_get(biz_data, "files", default=None)
        if files is None and isinstance(biz_data, dict):
            files = []
        return {"ok": True, "files": files or []}

    def wait_for_files(self, file_ids, timeout=180.0, interval=1.0):
        '''Poll `fetch_files` until every id is parsed or the timeout expires.

        Returns `{"ok": True, "files": [...]}` on success, or
        `{"ok": False, "error": str, "files": [...]}` on a parse failure.
        '''
        ids = [str(item) for item in (file_ids or []) if item]
        if not ids:
            return {"ok": True, "files": []}

        deadline = time.time() + max(1.0, float(timeout))
        last = []
        while True:
            fetched = self.fetch_files(ids)
            if not fetched.get("ok"):
                return {"ok": False, "error": fetched.get("error"), "files": last}
            last = fetched.get("files") or []
            states = {}
            for entry in last:
                if isinstance(entry, dict):
                    states[str(entry.get("id") or "")] = str(entry.get("status") or "").upper()
            pending = [
                file_id
                for file_id in ids
                if states.get(file_id) not in FILE_SUCCESS_STATUSES
                and states.get(file_id) not in FILE_FAILURE_STATUSES
            ]
            failed = {
                file_id: states.get(file_id)
                for file_id in ids
                if states.get(file_id) in FILE_FAILURE_STATUSES
            }
            if failed:
                detail = ", ".join(f"{key}={value}" for key, value in failed.items())
                return {
                    "ok": False,
                    "error": f"DeepSeek could not parse file(s): {detail}",
                    "files": last,
                }
            if not pending:
                return {"ok": True, "files": last}
            if time.time() >= deadline:
                return {
                    "ok": False,
                    "error": "Timed out waiting for DeepSeek to parse file(s): "
                    + ", ".join(pending),
                    "files": last,
                }
            time.sleep(max(0.1, float(interval)))

    # -- payload ----------------------------------------------------------- #

    def build_completion_payload(self, prompt, model_type=MODEL_TYPE_DEFAULT,
                                 thinking_enabled=False, search_enabled=False,
                                 reasoning_effort=None, parent_message_id=None,
                                 extra_payload=None, ref_file_ids=None):
        '''Build the `/chat/completion` body.

        Core reverse-engineered fields are always present. The newer V4.x
        `thinking` / `reasoning_effort` parameters are added only when the
        caller opts into them, so plain web requests stay byte-compatible.
        '''
        payload = {
            "chat_session_id": self.chat_session_id,
            "parent_message_id": (
                self.parent_message_id if parent_message_id is None else parent_message_id
            ),
            "model_type": model_type,
            "prompt": prompt,
            "ref_file_ids": list(ref_file_ids or []),
            "thinking_enabled": bool(thinking_enabled),
            "search_enabled": bool(search_enabled),
            "action": None,
            "preempt": False,
        }

        effort = normalize_reasoning_effort(reasoning_effort)
        if effort is not None:
            payload["reasoning_effort"] = effort
            payload["thinking"] = {
                "type": "disabled" if effort == "none" else "enabled",
            }
            payload["thinking_enabled"] = effort != "none"
        elif thinking_enabled:
            # DeepThink toggle in the legacy shape.
            payload["thinking"] = {"type": "enabled"}

        if extra_payload:
            payload.update(extra_payload)
        return payload

    # -- streaming --------------------------------------------------------- #

    def send_message(self, message, printing=None, thinking_enabled=False,
                     search_enabled=False, model_type=MODEL_TYPE_DEFAULT,
                     reasoning_effort=None, on_event=None, extra_payload=None,
                     ref_file_ids=None):
        with self._lock:
            return self._send_message_locked(
                message, printing=printing, thinking_enabled=thinking_enabled,
                search_enabled=search_enabled, model_type=model_type,
                reasoning_effort=reasoning_effort, on_event=on_event,
                extra_payload=extra_payload, ref_file_ids=ref_file_ids,
            )

    def _send_message_locked(self, message, printing=None, thinking_enabled=False,
                             search_enabled=False, model_type=MODEL_TYPE_DEFAULT,
                             reasoning_effort=None, on_event=None, extra_payload=None,
                             ref_file_ids=None):
        '''Send one prompt and stream the answer.

        `printing`
            True to print live chunks to stdout, or a callable
            `(kind, payload)` that receives the same events.
        `on_event`
            Optional callable `(kind, payload)` where kind is one of
            `think`, `response`, `search`, `tip`, `citation`, `status`,
            `mode`, `end`. Used by the OpenAI-compatible server.
        '''
        try:
            model_type = normalize_model_type(model_type)
        except ValueError as exc:
            return {"ok": False, "content": str(exc)}

        if not self.chat_session_id:
            if not self.create_chat_session():
                return {
                    "ok": False,
                    "content": f"Can't create chat session. {self.last_error or ''}".strip(),
                }

        payload = self.build_completion_payload(
            message,
            model_type=model_type,
            thinking_enabled=thinking_enabled,
            search_enabled=search_enabled,
            reasoning_effort=reasoning_effort,
            extra_payload=extra_payload,
            ref_file_ids=ref_file_ids,
        )

        def print_event(kind, data):
            if kind in ("think", "response"):
                print(data, end="", flush=True)
            elif kind == "search":
                print(data, end="", flush=True)
            elif kind == "tip":
                return
            elif kind == "mode":
                print(f"\n\n-----\nSTART {data}\n", end="", flush=True)
            elif kind == "status":
                print(f"\n\n-----\n{data}", end="", flush=True)
            elif kind == "citation":
                label = data.get("title") or data.get("site_name") or "UNKNOWN"
                site = data.get("site_name") or "UNKNOWN"
                print(f"\n{data.get('cite_index', '?')}. [{label} - {site}]({data.get('url')})\n", end="", flush=True)
                if data.get("snippet"):
                    print(f"> {data['snippet']}\n", end="", flush=True)
            elif kind == "end":
                summary = "\nFinished generating..."
                if data.get("thinktime"):
                    summary += f" Thinking time: {data['thinktime']}"
                if data.get("token_usage") is not None:
                    summary += f" Total tokens: {data['token_usage']}"
                if data.get("title"):
                    summary += f" Title: {data['title']}"
                print(summary, end="", flush=True)

        def emit(kind, data):
            if callable(printing) and printing is not True:
                printing(kind, data)
            elif printing:
                print_event(kind, data)
            if on_event is not None:
                on_event(kind, data)

        stream = DeepSeekStreamParser(emit=emit)

        def parse_output(data, line=""):
            '''Walk one SSE data payload, updating the shared stream state.'''
            stream.parse_payload(data, line)

        url = f"{self.base_url}{COMPLETION_PATH}"
        attempts = self.pow_retries
        response = None

        for attempt in range(1, attempts + 1):
            pow_response, failure = self.fresh_pow_proof()
            if pow_response is None:
                if attempt < attempts:
                    time.sleep(POW_RETRY_BACKOFF * attempt)
                    continue
                return {"ok": False, "content": failure}

            headers = self._session_headers()
            headers["x-ds-pow-response"] = pow_response
            headers["accept"] = "text/event-stream"

            try:
                response = self.session.post(
                    url,
                    headers=headers,
                    data=json.dumps(payload),
                    timeout=self.timeout,
                    stream=True,
                )
            except requests.RequestException as exc:
                self.last_error = str(exc)
                if attempt < attempts:
                    time.sleep(POW_RETRY_BACKOFF * attempt)
                    continue
                return {"ok": False, "content": f"Request to DeepSeek failed: {exc}"}

            content_type = response.headers.get("content-type", "")
            if response.status_code == 200 and "text/event-stream" in content_type:
                break

            body = getattr(response, "text", "")
            self.last_error = f"HTTP {response.status_code}: {body}"[:500]
            retryable = (
                is_pow_rejection(body)
                or response.status_code in RETRYABLE_STATUS_CODES
            )
            if retryable and attempt < attempts:
                time.sleep(POW_RETRY_BACKOFF * attempt)
                continue
            if response.status_code != 200:
                return {
                    "ok": False,
                    "content": f"HTTP {response.status_code}: {body}"[:2000],
                    "status_code": response.status_code,
                }
            return {"ok": False, "content": body}

        try:
            if printing:
                print("", flush=True)

            for raw_line in response.iter_lines(decode_unicode=False):
                stream.feed_line(raw_line)

            if stream.error:
                return {"ok": False, "content": stream.error, "chat_session_id": self.chat_session_id}

            if stream.message_id is None and stream.response_message_id is not None:
                stream.message_id = stream.response_message_id
            if stream.message_id is not None:
                self.parent_message_id = stream.message_id

            emit("end", {
                "thinktime": stream.thinktime,
                "token_usage": stream.token_usage,
                "title": stream.title,
            })

            result = {
                "thinking_enabled": bool(thinking_enabled),
                "search_enabled": bool(search_enabled),
                "model_type": model_type,
                "response": stream.respond,
                "thought": stream.think,
                "thinktime": stream.thinktime,
                "token_usage": stream.token_usage,
                "chat_session_id": self.chat_session_id,
                "parent_message_id": self.parent_message_id,
                "ref_file_ids": list(ref_file_ids or []),
            }
            if reasoning_effort:
                result["reasoning_effort"] = normalize_reasoning_effort(reasoning_effort)
            if len(stream.title) > 0:
                result["title"] = stream.title
            if stream.citation:
                result["citation"] = stream.citation
            if stream.unparsed:
                result["unparsed"] = stream.unparsed
            return {"ok": True, "content": result}
        except Exception as exc:
            print(backtrace())
            return {"ok": False, "content": str(exc)}
