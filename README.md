# DeepSeek API (unofficial)

This project reverse-engineers the web interface of DeepSeek at [its official website](https://chat.deepseek.com) and provides simple programmatic access to the otherwise complicated web interface.

The web client moved to a new session envelope and a new streaming format with the V4.1 release, so this version tracks the current network structure: sessions are read from `data.biz_data.chat_session.id` (with fallbacks), and the stream parser understands the modern patch frames used by `deepseek-flash` and the expert models.

On top of the raw client, `server.py` is a structured **OpenAI- and Anthropic-compatible gateway** that real coding agents (Codex, OpenCode, Claude Code, Aider, Cline, Continue, …) can talk to.

## Features

- Simple API client for DeepSeek chat functionality.
- OpenAI-compatible HTTP server: Chat Completions, **Responses**, legacy Completions, Files.
- Anthropic Messages endpoint, so Claude Code works against it.
- Strict request validation with OpenAI-shaped error objects.
- Prompt-emulated tool calling, structured output (`json_schema`), and system/developer instructions.
- File attachments: images, PDF, Word, PowerPoint, Excel, ebooks, text and code — several files per request — with a local text-extraction fallback.
- Per-request credentials, so one deployment can serve several accounts and work behind a proxy.
- Mostly bypasses the need for manual browser interaction.
- Lightweight and easy to integrate.
- Provides Markdown syntax for AI outputs.
- Supports the fast **DeepSeek V4.1 Flash** family and the **V4 Pro** expert family, with optional reasoning (DeepThink) and `reasoning_effort` control.
- Tolerant stream parsing: unknown frames are reported in the result instead of aborting the stream.

## Authentication

To use this API, you need two tokens from your DeepSeek account:

1. **ds_session_id** - A cookie value
2. **authorization_token** - A Bearer token in request headers

### How to obtain tokens

1. Log in to [chat.deepseek.com](https://chat.deepseek.com) in your browser
2. Open Developer Tools (F12) and go to the **Network** tab
3. Send any message in the chat
4. Find the POST request to `completion` in the network tab and click on it
5. In the request headers, find:
   - **Cookie** → Copy the `ds_session_id` value
   - **authorization** → Copy the Bearer token (e.g., `Bearer ...` (including the "Bearer " prefix))

### How to store tokens

Create a `tokens` file in the project root with two lines:

```
<ds_session_id>
<authorization_token>
```

Example `tokens` file:
```
35******************************775
Bearer sm*************************************************oT6
```

Alternatively, set environment variables:
```bash
export DS_SESSION_ID="your_session_id"
export AUTHORIZATION_TOKEN="Bearer your_token"
```

### Per-request credentials (cloud deployments)

A request may carry its own credentials instead of the deployment-wide ones:

```bash
# Authorization: Bearer <ds_session_id>:<token>
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $DS_SESSION_ID:$AUTHORIZATION_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-flash", "messages": [{"role": "user", "content": "Hi"}]}'
```

The equivalent headers are `X-DeepSeek-Session-Id` and `X-DeepSeek-Token`. Requests that
carry neither fall back to `DS_SESSION_ID` / `AUTHORIZATION_TOKEN` / `tokens`. Set
`PROXY_API_KEY` to require a shared key, and `REQUIRE_CLIENT_CREDENTIALS=1` to refuse the
fallback entirely. With `PROXY_API_KEY` unset and no stored tokens, the server still
starts — it answers `401 missing_credentials` until a client sends credentials.

## Usage

### Option 1: CLI Script

Run the interactive CLI:
```bash
python main.py
```

The script streams the answer directly to the terminal from inside `send_message`, so nothing is printed again by the caller. It uses `deepseek-flash` with `reasoning_effort="high"`.

### Option 2: OpenAI-Compatible Server

```bash
pip install -r requirements.txt
python server.py --host 0.0.0.0 --port 8000
```

`server:app` is an ASGI3 front-end, so the gateway also runs under Uvicorn
(Flask itself is WSGI; requests are bridged through `asgiref`, and SSE bodies
stream chunk by chunk). The plain WSGI app is exported as `server:flask_app`
for gunicorn/waitress, and `python server.py` still serves it directly.

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
# or WSGI:
gunicorn server:flask_app -b 0.0.0.0:8000
```

`POST /v1/chat/completions`, streaming, tool calls and attachments work with the official
SDKs and with any client that speaks the OpenAI wire format.

```bash
# List available models
curl http://localhost:8000/v1/models

# Chat completion (non-streaming)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-flash", "messages": [{"role": "user", "content": "Hello!"}]}'

# Reasoning completion with explicit effort
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-flash-think", "reasoning_effort": "high", "messages": [{"role": "user", "content": "Explain PoW in one paragraph."}]}'

# Streaming
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-flash", "stream": true, "messages": [{"role": "user", "content": "Hello!"}]}'

# Responses API
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-flash", "instructions": "Be brief.", "input": "Hello!"}'
```

**Supported models:**

| Model | Model type | Thinking |
| --- | --- | --- |
| `deepseek-flash` | `default` (V4.1 Flash) | off |
| `deepseek-flash-think` | `default` (V4.1 Flash) | on |
| `deepseek-v4-pro` | `expert` (V4 Pro) | off |
| `deepseek-v4-pro-think` | `expert` (V4 Pro) | on |
| `deepseek-chat` | legacy alias for `deepseek-flash` | off |
| `deepseek-reasoner` | legacy alias for `deepseek-flash` | on |

Model names are normalised, so these also resolve correctly: `flash`, `instant`, `deepseek-v4-flash`, `v4.1-flash`, `pro`, `expert`, `deepseek-v4-pro`. A `provider/` prefix (`deepseek/deepseek-flash`) is also accepted.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (stream + non-stream) |
| `POST` | `/v1/responses` | OpenAI Responses API (stream + non-stream) |
| `GET` | `/v1/responses/<id>` | Retrieve a stored response |
| `POST` | `/v1/messages` | Anthropic Messages (Claude Code) |
| `POST` | `/v1/messages/count_tokens` | Anthropic token count |
| `POST` | `/v1/completions` | Legacy OpenAI text completions |
| `POST` | `/v1/files` | Upload an image or document |
| `GET` | `/v1/files` | List uploaded files |
| `GET` | `/v1/files/<id>` | Retrieve one file |
| `GET` | `/v1/files/<id>/content` | Extracted plain text, when available |
| `DELETE` | `/v1/files/<id>` | Forget one file |
| `GET` | `/v1/models` | Model list |
| `GET` | `/v1/models/<id>` | One model |
| `GET` | `/v1/models/capabilities` | Capabilities and supported endpoints |
| `GET` | `/health`, `/readyz` | Liveness / readiness |
| `GET` | `/`, `/ui` | Minimal browser client |

### Chat Completions parameters

| Parameter | Handling |
| --- | --- |
| `model` | Required; mapped to `model_type` + thinking flags |
| `messages` | `system`, `developer`, `user`, `assistant`, `tool`, `function`; string or content-part arrays |
| `stream` | SSE, ending with `finish_reason`, an optional usage chunk, then `data: [DONE]` |
| `stream_options.include_usage` | Adds the final usage-only chunk |
| `tools`, `functions` | Function tools (see [Tool calling](#tool-calling)) |
| `tool_choice` | `none`, `auto`, `required`, or `{type: function, function: {name}}` |
| `response_format` | `text`, `json_object`, or `json_schema` (`strict` accepted) |
| `reasoning_effort` / `reasoning.effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
| `thinking` / `thinking_enabled` | Boolean or `{type: enabled\|disabled}` |
| `search_enabled` | Enables the web-search turn |
| `max_tokens` / `max_completion_tokens` | Validated and passed as a length instruction |
| `stop` | Applied to the assembled answer |
| `session_id` | Reuses one DeepSeek conversation; sends only the new turn |
| `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `logprobs`, `n` | Validated (range-checked) but not forwarded — the web chat exposes no sampling controls. `n` must be 1 |
| `user`, `metadata`, `store` | Accepted, echoed, never sent upstream |

Unknown parameters are ignored so vendor extensions do not break agent clients; known
parameters are strictly type- and range-checked, and violations return `400` with
`error.param` naming the offending field.

`reasoning_effort: "none"` forces thinking off; any other effort turns it on.
Thinking text is returned as `reasoning_content` on `choices[0].message` (and as
`reasoning_content` deltas while streaming), while the answer is `content`.
Streaming ends with a `finish_reason` chunk, an optional usage-only chunk, and
`data: [DONE]`.

### Responses API

`POST /v1/responses` accepts the OpenAI shape and mirrors DeepSeek's documented
compatibility:

| Field | Support |
| --- | --- |
| `input` | String or array of `message`, `function_call`, `function_call_output`, `custom_tool_call`, `custom_tool_call_output` items |
| `instructions` | Inserted as the first system block |
| `tools` | `{"type": "function", "name", "parameters"}` and `{"type": "custom", "name": "apply_patch"}`; `web_search` enables the web-search turn |
| `tool_choice` | `none`, `auto`, `required`, `{type: function, name}` |
| `reasoning.effort` | Forwarded |
| `text.format` | `text`, `json_object`, `json_schema` |
| `max_output_tokens`, `temperature`, `top_p`, `parallel_tool_calls`, `user`, `metadata` | Validated and echoed |
| `previous_response_id` | Supported in-process: the stored input and output are replayed into the prompt |
| `store` | Accepted; responses stay in this process only |
| `truncation`, `include`, `background`, `prompt`, `conversation`, `max_tool_calls`, `service_tier` | Accepted and ignored |

Responses return a `response` object with `output` items (`reasoning`, `message` with
`output_text`, `function_call`), `usage` with `input_tokens` / `output_tokens` /
`reasoning_tokens`, and `status: "completed"`. Streaming emits the standard sequence:
`response.created`, `response.in_progress`, `response.output_item.added`,
`response.content_part.added`, `response.reasoning_text.delta`,
`response.output_text.delta`, `.done` events, and a final `response.completed`
carrying the full object. There is no `data: [DONE]`, matching the Responses API.

Reasoning items carry the DeepSeek thought as `reasoning_text`; with
`"reasoning": {"summary": "auto"}` they also stream as
`response.reasoning_summary_text.delta` (what Codex renders), and with
`"include": ["reasoning.encrypted_content"]` the item carries an opaque
`encrypted_content` so stateless clients can replay it. Anthropic `thinking` blocks
get a non-empty `signature` plus a `signature_delta`, as the Messages API expects.

### Tool calling

The web interface has no native function calling, so tools are **prompt-emulated**:

1. Declared tools are appended to the system block with a strict calling format.
2. The model is asked to answer with a fenced block:
   ```
   ```tool_call
   {"name": "read_file", "arguments": {"path": "/etc/hosts"}}
   ```
   ```
3. The answer is parsed back into OpenAI `tool_calls` (`finish_reason: "tool_calls"`),
   or Anthropic `tool_use` blocks (`stop_reason: "tool_use"`).

Accepted answer shapes are the fenced `tool_call` block (preferred), `<tool_call>…</tool_call>`,
a `{"tool_call": …}` / `{"tool_calls": …}` envelope, and `TOOL_CALL: name` + `arguments: {…}`.
The model also emits its own pretraining dialect instead of the requested format: the DSML
envelope (`<｜｜DSML｜｜tool_calls>`, `<｜｜DSML｜｜invoke name="…">`, `<｜｜DSML｜｜parameter name="…">`)
and the legacy special-token run (`tool_calls_begin … tool_sep …`). Both are parsed, removed
from the visible answer, and returned as ordinary tool calls, so a coding agent never sees
the markers as text. Bare `{"name": …, "arguments": …}` objects in prose are never executed,
and calls to tools that were not declared are dropped. Several calls may be returned in one
turn.

When tools are declared, streaming is buffered until the answer is complete so tool calls
can be emitted atomically; reasoning is still streamed live so long turns do not look
stalled. A model that ignores the format returns plain text with `finish_reason: "stop"` —
callers should handle that.

### Long agent turns

The web chat caps one input at roughly 40,000 characters and reports an oversized prompt
as ordinary content (`内容超长，请删减后再试`). The gateway never forwards that notice as an
answer:

- every prompt is budgeted (`DEEPSEEK_MAX_PROMPT_CHARS`, default `40000`);
- each tool result is shortened (`DEEPSEEK_MAX_TOOL_RESULT_CHARS`, default `16000`);
- when the budget is still exceeded, the middle of the conversation is replaced by
  `[Earlier context compacted by deepseek-web-gateway]`, keeping the system prompt, the
  first turn and the newest turns;
- if DeepSeek still refuses, the request is retried once on a fresh chat session with a
  harder compaction (40% of the budget), then fails with `code: "context_length_exceeded"`.
  A full remote session (`消息数量达到上限`) uses the same fresh-session retry.

### Attachments

Files are uploaded to DeepSeek's web file endpoint and referenced through `ref_file_ids`,
which is how the web UI attaches images and documents (PDF and Office files are parsed
server side, status `PENDING → PARSING → SUCCESS`).

```bash
# Upload once, reference the id from any request
curl http://localhost:8000/v1/files \
  -F purpose=assistants \
  -F file=@report.pdf

curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-flash", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Summarise the key points."},
        {"type": "file", "file": {"file_id": "file-..."}}]}]}'
```

Attachments can also be inline in the same request, and several files may be sent:

```json
{
  "model": "deepseek-flash",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Compare these two documents."},
    {"type": "file", "file_data": "data:application/pdf;base64,JVBERi0xLjQK..."},
    {"type": "input_file", "file_url": "https://example.com/spec.docx"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}}
  ]}]
}
```

Supported part types: `file`, `input_file`, `document`, `image_url`, `input_image`.
Sources: `file_id`, `file_data` (base64 or data URL), `file_url` (http/https), and
Anthropic's `{"type": "document", "source": {"type": "base64", ...}}`.

Limits follow the documented DeepSeek ones: 64 MiB for images, 100 MiB for PDF/Word/
PowerPoint, 32 MiB for text, spreadsheets and ebooks, 16 attachments per request, and
`DEEPSEEK_MAX_FILE_BYTES` / `DEEPSEEK_MAX_BODY_BYTES` as deployment caps. Remote URLs
are fetched only from public hosts (set `DEEPSEEK_ALLOW_PRIVATE_URLS=1` to allow
private networks), with a byte cap and timeout.

If the native upload is unavailable — for example `wasmtime` is missing, so the
proof-of-work cannot be solved — the server falls back to extracting text locally and
inlining it in the prompt. That fallback is stdlib-only for text/code, JSON, CSV,
`.docx`, `.pptx`, `.xlsx` and `.epub`; PDF text extraction additionally uses `pypdf`
when it is installed. `GET /v1/files/<id>/content` returns whatever text was extracted.

Uploaded-file metadata lives in memory (`DEEPSEEK_MAX_FILES`, default 256). On a
multi-instance deployment, send `file_data`/`file_url` inline or upload to the same
instance; restarting the server forgets local ids.

### Agent setup

**Codex CLI** (`~/.codex/config.toml`):

```toml
model = "deepseek-flash"
model_provider = "deepseek-web"

[model_providers.deepseek-web]
name = "DeepSeek Web"
base_url = "http://localhost:8000/v1"
env_key = "DEEPSEEK_WEB_KEY"
wire_api = "responses"
```

**OpenCode / Cline / Continue** — any OpenAI-compatible provider entry pointing at
`http://localhost:8000/v1` with a dummy key works; `deepseek-flash` and
`deepseek-flash-think` are the recommended ids, and `reasoning_content` is read
automatically.

**Claude Code**:

```bash
export ANTHROPIC_BASE_URL="http://localhost:8000"
export ANTHROPIC_AUTH_TOKEN="<ds_session_id>:<token>"
claude --model deepseek-flash
```

**Aider**:

```bash
aider --openai-api-base http://localhost:8000/v1 --openai-api-key dummy \
      --model openai/deepseek-flash
```

Set `ANTHROPIC_AUTH_TOKEN` / the OpenAI key to `<ds_session_id>:<token>` to use
per-request credentials on a shared deployment.

### Python API

```python
from DeepSeekAPI import (
    DeepSeekChat,
    DeepSeekChatExample,
    DeepSeekChatIOMethods,
    resolve_model_config,
)

# Initialize with tokens
chat = DeepSeekChat(ds_session_id, authorization_token)

# Fast model, no thinking
result = chat.send_message("Hello!", model_type="deepseek-flash")

# Reasoning model with explicit effort
result = chat.send_message(
    "Solve this problem",
    thinking_enabled=True,
    model_type="deepseek-flash",
    reasoning_effort="max",
)

if result["ok"]:
    data = result["content"]
    print(data["thought"])          # reasoning trace, if any
    print(data["response"])         # final answer
    print(data["chat_session_id"])  # session used for follow-ups
else:
    print("failed:", result["content"])
```

#### Attachments from Python

```python
uploaded = chat.upload_file(open("report.pdf", "rb").read(), "report.pdf", "application/pdf")
if uploaded["ok"]:
    chat.wait_for_files([uploaded["file_id"]], timeout=180)   # parse status
    result = chat.send_message(
        "Summarise this report.",
        ref_file_ids=[uploaded["file_id"]],
    )
```

`send_message` signature:

```python
send_message(message, printing=None, thinking_enabled=False, search_enabled=False,
             model_type="default", reasoning_effort=None, on_event=None,
             extra_payload=None, ref_file_ids=None)
```

It returns `{"ok": True, "content": {...}}` on success, where `content` contains `response`, `thought`, `thinktime`, `token_usage`, `chat_session_id`, `parent_message_id`, `model_type`, `ref_file_ids`, and optionally `title`, `reasoning_effort`, `citation` and `unparsed` (frames the parser did not recognise). On failure it returns `{"ok": False, "content": "<message>"}`.

`upload_file(data, filename, mime_type=None)` returns `{"ok": True, "file_id", "file"}` or
`{"ok": False, "error"}`; `wait_for_files(file_ids, timeout=180)` polls until every file is
parsed (or fails) and returns `{"ok": ..., "files": [...], "error": ...}`.

#### Live events

Pass a callable to `printing` or `on_event` to receive chunks as they arrive. Both accept `(kind, payload)`:

```python
def on_event(kind, payload):
    if kind == "think":
        print("[thinking]", payload, end="")
    elif kind == "response":
        print(payload, end="")

chat.send_message("Explain SSE patches", model_type="deepseek-flash", on_event=on_event)
```

The event kinds are `think`, `response`, `search`, `tip`, `citation`, `status`, `mode`, and `end`. The `end` payload carries `thinktime`, `token_usage` and `title`.

#### Markdown rendering

```python
DeepSeekChatExample(
    ds_session_id,
    authorization_token,
    "Your message",
    DeepSeekChatIOMethods.STREAMDOWN,
    thinking_enabled=True,
    search_enabled=False,
    model_type="deepseek-flash",
    reasoning_effort="high",
)
```

#### Model helpers

```python
from DeepSeekAPI import normalize_model_type, normalize_reasoning_effort, resolve_model_config

normalize_model_type("deepseek-v4-pro")        # -> "expert"
normalize_reasoning_effort("medium")           # -> "high"
resolve_model_config("deepseek-flash-think")   # -> ("default", True, None)
```

`resolve_model_config(model, thinking_enabled=None, reasoning_effort=None)` returns `(model_type, thinking_enabled, reasoning_effort)` and is what the HTTP server uses to map OpenAI-style names onto web flags.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address |
| `DS_SESSION_ID`, `AUTHORIZATION_TOKEN` | – | Deployment-wide credentials |
| `PROXY_API_KEY` | – | Require `Authorization: Bearer <key>` (or `x-api-key`) |
| `REQUIRE_CLIENT_CREDENTIALS` | `0` | Refuse the deployment-wide fallback |
| `CORS_ORIGIN` | `*` | `Access-Control-Allow-Origin` |
| `DEEPSEEK_MAX_PROMPT_CHARS` | `40000` | Character budget for one web prompt |
| `DEEPSEEK_MAX_TOOL_RESULT_CHARS` | `16000` | Per-tool-result cap inside a prompt |
| `DEEPSEEK_BASE_URL` | `https://chat.deepseek.com` | Override the web API origin |
| `DEEPSEEK_MAX_SESSIONS` | `32` | Cached DeepSeek conversations |
| `DEEPSEEK_MAX_FILES` | `256` | Uploaded-file records kept in memory |
| `DEEPSEEK_MAX_STORED_RESPONSES` | `256` | Responses kept for `previous_response_id` |
| `DEEPSEEK_MAX_ATTACHMENTS` | `16` | Attachments per request |
| `DEEPSEEK_MAX_FILE_BYTES` | `104857600` | Largest accepted file |
| `DEEPSEEK_MAX_BODY_BYTES` | `167772160` | Largest request body |
| `DEEPSEEK_MAX_INLINE_FILE_CHARS` | `200000` | Text inlined from fallback extraction |
| `DEEPSEEK_MAX_DOWNLOAD_BYTES` | `104857600` | Cap for `file_url` downloads |
| `DEEPSEEK_DOWNLOAD_TIMEOUT` | `30` | Seconds for `file_url` downloads |
| `DEEPSEEK_ALLOW_PRIVATE_URLS` | `0` | Allow private/loopback download targets |

## Limitations

- This is an unofficial wrapper around the web chat. DeepSeek can change the private
  contract at any time; uploads and completions rely on that contract.
- Tool calling is prompt-emulated. The model can ignore the format, and there is no
  server-side schema enforcement of tool arguments.
- Sampling controls (`temperature`, `top_p`, penalties, `seed`) are validated and
  accepted but never forwarded, because the web endpoint has no such parameters.
- `max_tokens` is applied as a length instruction, not enforced by the upstream service.
- Usage is estimated (characters / 4) except completion tokens when DeepSeek reports
  them; prompt tokens are always an estimate.
- `n > 1`, `logprobs`, audio, embeddings and fine-tuning are not implemented.
- `previous_response_id`, stored responses, and `/v1/files` ids are per-process state.
- Native attachment upload needs `wasmtime` (for the proof-of-work solver). Without it,
  only text-extractable files work, through the local fallback.
- PDF text extraction without native upload needs the optional `pypdf` package.

## Network notes

- `chat_session/create` replies use the `{code, msg, data: {biz_code, biz_msg, biz_data}}` envelope. The new session id lives at `data.biz_data.chat_session.id`; the client also checks `data.biz_data.id`, `data.id` and other legacy locations before giving up.
- `/chat/completion` is a proof-of-work gated SSE endpoint. The client requests a challenge, solves it with the bundled WASM solver, and sends the result in the `x-ds-pow-response` header.
- `/file/upload_file` uses the same proof of work with `target_path: /api/v0/file/upload_file` and a multipart body; the resulting ids are polled through `GET /file/fetch_files?file_ids=a,b` until `SUCCESS`, then sent in `ref_file_ids`.
- Modern streams omit the older setup packets and send patch frames such as `{"p": "response/fragments/-1/content", "o": "APPEND", "v": "..."}` plus headerless `{"v": "..."}` chunks. Raw string chunks default to the `RESPONSE` mode when no mode marker is present.

## Dependencies

```bash
pip install -r requirements.txt
```

This project depends on `requests`, `wasmtime`, `flask` and the bundled streamdown rendering libraries. `pypdf` is optional and only used to extract PDF text without a native upload.

## Third-party assets

### streamdown
The `DeepSeekAPI/streamdown/` folder contains code from [Streamdown](https://github.com/day50-dev/Streamdown) and some of our modifications. All code in that directory, whether original or modified, remains under the [MIT license](DeepSeekAPI/streamdown/LICENSE.MIT).

**Files:**
- `DeepSeekAPI/plugins/latex.py` - Original Streamdown helper code for latex
- `DeepSeekAPI/streamdown/sd.py` - Original Streamdown code
- `DeepSeekAPI/streamdown/adapter.py` - Our adapter code
- `DeepSeekAPI/streamdown/__init__.py` - Our wrapper code

## Disclaimer

This project is **unofficial** and is not affiliated with, endorsed by, or connected to DeepSeek in any way. It works by reverse-engineering the DeepSeek web interface, which may violate DeepSeek's Terms of Service.

**Use at your own risk.** The authors are not responsible for:

- Account bans or suspensions
- Data loss or privacy breaches
- Service disruptions
- Any other issues resulting from using this software

You are solely responsible for ensuring your use of this software complies with:
- DeepSeek's Terms of Service
- All applicable laws and regulations
- Your local jurisdiction's requirements

You agree not to use this software for any illegal, harmful, or abusive purposes.

## License

This project is licensed under the GNU Affero General Public License v3.0.

See the [LICENSE](LICENSE) file for the full text.

The streamdown module is licensed under the MIT License.

See the [LICENSE.MIT](DeepSeekAPI/streamdown/LICENSE.MIT) file for the full text.
