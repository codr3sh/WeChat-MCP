from __future__ import annotations

import importlib
import os

import wechat_mcp.mcp_server as mcp_server


_READ_TOOLS = {"fetch_messages_by_chat", "scan_chats"}
_WRITE_TOOLS = {
    "reply_to_messages_by_chat",
    "add_contact_by_wechat_id",
    "publish_moment_without_media",
}


def _reload_with_env(send_enabled: bool) -> None:
    if send_enabled:
        os.environ["WECHAT_MCP_SEND_ENABLED"] = "1"
    else:
        os.environ.pop("WECHAT_MCP_SEND_ENABLED", None)
    importlib.reload(mcp_server)


def _registered_tool_names() -> set[str]:
    return {t.name for t in mcp_server.mcp._tool_manager.list_tools()}


def test_observation_mode_registers_only_read_tools() -> None:
    _reload_with_env(send_enabled=False)
    assert _registered_tool_names() == _READ_TOOLS
    assert mcp_server._SEND_ENABLED is False
    for name in _WRITE_TOOLS:
        assert not hasattr(mcp_server, name), (
            f"{name} must not be defined at module level in observation mode"
        )


def test_send_mode_registers_all_tools() -> None:
    _reload_with_env(send_enabled=True)
    assert _registered_tool_names() == _READ_TOOLS | _WRITE_TOOLS
    assert mcp_server._SEND_ENABLED is True
    for name in _WRITE_TOOLS:
        assert hasattr(mcp_server, name), (
            f"{name} must be defined at module level in send mode"
        )


def main() -> None:
    test_observation_mode_registers_only_read_tools()
    print("OK: observation mode registers only read tools")
    test_send_mode_registers_all_tools()
    print("OK: send mode registers all 5 tools")
    # Restore default environment for subsequent callers.
    os.environ.pop("WECHAT_MCP_SEND_ENABLED", None)


if __name__ == "__main__":
    main()
