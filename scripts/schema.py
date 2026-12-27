"""Canonical Omarchy Voice Router prompt, tool schema, and validator.

Matches Omarchy's stock RoutedVoiceBrain schema in default/voice/omarchy_voice/brain.py.
"""
from __future__ import annotations

from typing import Any

ROUTER_SYSTEM_PROMPT = (
    "Omarchy Voice Router. Call exactly one tool. "
    "Use local desktop tools ONLY for explicit OS/app/panel/media/window/workspace/theme/search/timer commands, "
    "dictate_text ONLY when explicitly asked to dictate or type literal text into the focused window, "
    "see_screen for visual screen inspection, quick_reply ONLY for trivial greetings/thanks/checks/tiny math, "
    "escalate(target='local') for all questions/explanations/writing/opinions/conversational statements/follow-ups, "
    "and escalate(target='agent') for coding/repo-search/git/PRs/CI/deployments/files/browser-login/emails/todos/debugging."
)

ROUTER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Open app/webapp/browser/terminal/editor/files",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_panel",
            "description": "Open Omarchy desktop panel",
            "parameters": {
                "type": "object",
                "properties": {
                    "panel": {
                        "type": "string",
                        "enum": [
                            "audio",
                            "bluetooth",
                            "network",
                            "monitor",
                            "clipboard",
                            "emojis",
                            "menu",
                            "apps",
                            "weather",
                            "speedtest",
                            "power",
                            "agents",
                            "local-models",
                            "reminders",
                        ],
                    }
                },
                "required": ["panel"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open website URL in browser (optional private)",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "private": {"type": "boolean"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search Google, YouTube, or public GitHub in browser",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "engine": {"type": "string", "enum": ["google", "youtube", "github"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_theme",
            "description": "Switch theme by name or next_background for wallpaper",
            "parameters": {
                "type": "object",
                "properties": {"theme": {"type": "string"}},
                "required": ["theme"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_audio",
            "description": "Audio mute/unmute/up/down/set (0-100)",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["mute", "unmute", "up", "down", "set"]},
                    "value": {"type": "integer"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_display",
            "description": "Display brightness up/down/set (1-100) or nightlight",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["up", "down", "set", "nightlight"]},
                    "value": {"type": "integer"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "media_control",
            "description": "Media play_pause/next/previous/stop/status",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["play_pause", "next", "previous", "stop", "status"],
                    }
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "window_action",
            "description": "Active window close/fullscreen/float/toggle_split/center/focus/swap/move_workspace",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "close",
                            "fullscreen",
                            "float",
                            "toggle_split",
                            "center",
                            "focus_left",
                            "focus_right",
                            "focus_up",
                            "focus_down",
                            "swap_left",
                            "swap_right",
                            "move_workspace",
                        ],
                    },
                    "workspace": {"type": "integer"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_workspace",
            "description": "Switch workspace 1-10, next, or previous",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "desktop_action",
            "description": "OS capture/toggle/status/timer/cancel_tasks",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "screenshot",
                            "screenrecord",
                            "color_picker",
                            "lock",
                            "screensaver",
                            "battery",
                            "time",
                            "date",
                            "power_performance",
                            "power_balanced",
                            "power_saver",
                            "toggle_idle",
                            "toggle_dnd",
                            "toggle_bar",
                            "toggle_animations",
                            "clear_notifications",
                            "set_timer",
                            "cancel_tasks",
                        ],
                    },
                    "minutes": {"type": "integer"},
                    "label": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dictate_text",
            "description": "Type or dictate spoken text directly into the currently focused app",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "see_screen",
            "description": "Inspect screen via silent screenshot",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "quick_reply",
            "description": "1-sentence reply for trivial greetings/thanks/checks/math",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate",
            "description": "Escalate to local LLM for knowledge/chat/writing or coding agent for repo/git/shell/email/login tasks",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string", "enum": ["local", "agent"]}},
                "required": ["target"],
            },
        },
    },
]

TOOL_SPEC_BY_NAME: dict[str, dict[str, Any]] = {
    t["function"]["name"]: t["function"]["parameters"] for t in ROUTER_TOOLS
}

SIDE_EFFECT_TOOLS = frozenset({
    "open_app",
    "open_panel",
    "open_url",
    "web_search",
    "set_theme",
    "adjust_audio",
    "adjust_display",
    "media_control",
    "window_action",
    "switch_workspace",
    "desktop_action",
    "dictate_text",
})


def validate_tool_call(name: str, args: dict[str, Any]) -> None:
    if name not in TOOL_SPEC_BY_NAME:
        raise ValueError(f"Unknown tool {name!r}")
    if not isinstance(args, dict):
        raise ValueError(f"Args for {name} must be dict, got {type(args)}")
    spec = TOOL_SPEC_BY_NAME[name]
    props = spec["properties"]
    for req in spec.get("required", ()):
        if req not in args:
            raise ValueError(f"Missing required arg {req!r} for {name}")
    for key, val in args.items():
        if key not in props:
            raise ValueError(f"Unknown arg {key!r} for {name}")
        p = props[key]
        ptype = p["type"]
        if ptype == "string":
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{name}.{key} must be non-empty string, got {val!r}")
            if "enum" in p and val not in p["enum"]:
                raise ValueError(f"{name}.{key}={val!r} not in {p['enum']}")
        elif ptype == "integer":
            if not isinstance(val, int) or isinstance(val, bool):
                raise ValueError(f"{name}.{key} must be int, got {val!r}")
        elif ptype == "boolean":
            if not isinstance(val, bool):
                raise ValueError(f"{name}.{key} must be bool, got {val!r}")
