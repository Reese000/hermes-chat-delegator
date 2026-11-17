# Model Fix: Mimo v2.5 Default

## Issue
The Hermes Chat Delegator MCP server was not specifying a default model when creating sessions. This caused the Hermes backend to use its configured default (Opus 5), which is not available to non-pro users.

## Fix
**File:** `hermes_chat_delegator/server.py` line 704

Changed from:
```python
if model:
    params["model"] = model
```

To:
```python
# Default to mimo-v2.5 (non-pro) if no model specified
params["model"] = model or "xiaomi/mimo-v2.5"
```

## Impact
- When agents create chat sessions without specifying a model, the MCP now defaults to `xiaomi/mimo-v2.5` (the non-pro MiMo v2.5 model)
- Agents can still override this by passing a `model` parameter to `create_chat`
- The `set_model` tool still allows switching models mid-conversation
- All 87 existing tests pass with this change ✅

## Testing
```
============================= test session starts =============================
platform win32 -- Python 3.12.7, pytest-9.1.1, pluggy-1.6.0
collected 87 items

tests\test_server.py ........................................................ [100%]

============================= 87 passed in 12.60s =============================
```

## Deployment
The MCP server is ready to use. When run by an MCP client (Claude Code, Cursor, etc.):
1. Auto-discovers Hermes backend on port 62607 ✅
2. Defaults all new sessions to mimo-v2.5 ✅
3. Supports all 14 tools (create_chat, send_prompt, set_model, etc.) ✅
