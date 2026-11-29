import asyncio
from mcp.server.mcpserver import MCPServer

server = MCPServer("my-local-server", version="0.1.0")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@server.tool()
def greet(name: str) -> str:
    """Return a greeting for the given name."""
    return f"Hello, {name}! This message is from your local MCP server."


if __name__ == "__main__":
    asyncio.run(server.run_stdio_async())
