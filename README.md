# DeepSeek API (unofficial)

This project reverse-engineers the web interface of DeepSeek at [its official website](https://chat.deepseek.com) and provides simple programmatic access to the otherwise complicated web interface.

The web client moved to a new session envelope and a new streaming format with the V4.1 release, so this version tracks the current network structure: sessions are read from `data.biz_data.chat_session.id` (with fallbacks), and the stream parser understands the modern patch frames used by `deepseek-flash` and the expert models.

## Features

- Simple API client for DeepSeek chat functionality.
- OpenAI-compatible HTTP server for easy integration with existing tools.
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

The environment variables are what `server.py` falls back to when no `tokens` file exists.

## Usage

### Option 1: CLI Script

Run the interactive CLI:
```bash
python main.py
```

The script streams the answer directly to the terminal from inside `send_message`, so nothing is printed again by the caller. It uses `deepseek-flash` with `reasoning_effort="high"`.

### Option 2: OpenAI-Compatible Server

Start the HTTP server:
```bash
python server.py --host 0.0.0.0 --port 8000
```

Then use it with any OpenAI-compatible client:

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

Model names are normalised, so these also resolve correctly: `flash`, `instant`, `deepseek-v4-flash`, `v4.1-flash`, `pro`, `expert`, `deepseek-v4-pro`.

**Extra request fields** (optional, all ignored when absent):

| Field | Meaning |
| --- | --- |
| `thinking` | `{"type": "enabled"}` / `{"type": "disabled"}`, or a boolean shorthand |
| `thinking_enabled` | Boolean shorthand for the same toggle |
| `reasoning_effort` | `none`, `low`, `high`, `max` (`minimal`, `medium`, `xhigh`, `ultra` are accepted aliases) |
| `reasoning` | `{"effort": "..."}` object form |
| `search_enabled` | Enable web search for the turn |
| `session_id` | Client key used to reuse one DeepSeek conversation across turns |

`reasoning_effort: "none"` forces thinking off; any other effort turns it on. The newer `thinking` / `reasoning_effort` fields are only added to the web payload when a caller opts in, so plain requests keep the legacy body shape.

**Responses:** thinking text is returned as `reasoning_content` on `choices[0].message` (and as `reasoning_content` deltas while streaming), while the answer is returned as `content`. Streaming responses end with a `finish_reason: "stop"` chunk, an optional usage-only chunk, and `data: [DONE]`.

`GET /health` is a liveness probe.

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

`send_message` signature:

```python
send_message(message, printing=None, thinking_enabled=False, search_enabled=False,
             model_type="default", reasoning_effort=None, on_event=None,
             extra_payload=None)
```

It returns `{"ok": True, "content": {...}}` on success, where `content` contains `response`, `thought`, `thinktime`, `token_usage`, `chat_session_id`, `parent_message_id`, `model_type`, and optionally `title`, `reasoning_effort`, `citation` and `unparsed` (frames the parser did not recognise). On failure it returns `{"ok": False, "content": "<message>"}`.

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

## Network notes

- `chat_session/create` replies use the `{code, msg, data: {biz_code, biz_msg, biz_data}}` envelope. The new session id lives at `data.biz_data.chat_session.id`; the client also checks `data.biz_data.id`, `data.id` and other legacy locations before giving up.
- `/chat/completion` is a proof-of-work gated SSE endpoint. The client requests a challenge, solves it with the bundled WASM solver, and sends the result in the `x-ds-pow-response` header.
- Modern streams omit the older setup packets and send patch frames such as `{"p": "response/fragments/-1/content", "o": "APPEND", "v": "..."}` plus headerless `{"v": "..."}` chunks. Raw string chunks default to the `RESPONSE` mode when no mode marker is present.

## Dependencies

```bash
pip install -r requirements.txt
```

This project depends on `requests`, `wasmtime`, `flask` and the bundled streamdown rendering libraries.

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
