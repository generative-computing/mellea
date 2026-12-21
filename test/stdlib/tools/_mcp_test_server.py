# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal MCP server for the transport tests in `test_mcp_transports.py`.

Usage:
    python _mcp_test_server.py stdio
    python _mcp_test_server.py streamable_http <port>
    python _mcp_test_server.py sse <port>
"""

import sys

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("mellea-test-server")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool()
def explode() -> str:
    """Always fail."""
    raise ToolError("boom")


if __name__ == "__main__":
    transport = sys.argv[1]
    if transport == "stdio":
        server.run("stdio")
    else:
        import uvicorn

        app = (
            server.streamable_http_app()
            if transport == "streamable_http"
            else server.sse_app()
        )
        uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
