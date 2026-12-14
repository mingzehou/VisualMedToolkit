from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import Any


@lru_cache(maxsize=1)
def get_catalog() -> dict[str, Any]:
    """Load the versioned, machine-readable task and tool registry."""
    return json.loads(files("visual_med_toolkit").joinpath("catalog.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _tools_by_id() -> dict[str, dict[str, Any]]:
    return {
        tool["id"]: tool
        for category in get_catalog()["categories"]
        for tool in category["entries"]
    }


def list_tools() -> list[dict[str, Any]]:
    return list(_tools_by_id().values())


def get_tool(tool_id: str) -> dict[str, Any]:
    try:
        return _tools_by_id()[tool_id]
    except KeyError as exc:
        raise ValueError(f"Unknown tool: {tool_id}") from exc
