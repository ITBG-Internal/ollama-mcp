"""
ollama-mcp: Мост между локальной Ollama и MCP-серверами.

Запускает MCP-серверы, получает их tools, конвертирует в формат
OpenAI function calling и использует через Ollama chat API.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPManager:
    """Управляет подключениями к MCP-серверам."""

    def __init__(self):
        self.sessions: dict[str, ClientSession] = {}
        self.tool_map: dict[str, str] = {}  # tool_name -> server_name
        self._contexts = []
        self._streams = []

    async def connect(self, config_path: str):
        with open(config_path) as f:
            config = json.load(f)

        servers = config.get("mcpServers", {})
        for name, server_conf in servers.items():
            try:
                await self._connect_server(name, server_conf)
                print(f"[+] MCP-сервер '{name}' подключён")
            except Exception as e:
                print(f"[!] Ошибка подключения к '{name}': {e}")

    async def _connect_server(self, name: str, conf: dict):
        params = StdioServerParameters(
            command=conf["command"],
            args=conf.get("args", []),
            env=conf.get("env"),
        )
        ctx = stdio_client(params)
        streams = await ctx.__aenter__()
        self._contexts.append(ctx)

        session = ClientSession(*streams)
        await session.__aenter__()
        self._streams.append(session)

        await session.initialize()
        self.sessions[name] = session

        tools_result = await session.list_tools()
        for tool in tools_result.tools:
            full_name = f"{name}__{tool.name}"
            self.tool_map[full_name] = name
            print(f"    tool: {full_name}")

    async def get_tools_openai_format(self) -> list[dict]:
        """Возвращает все tools в формате OpenAI function calling."""
        tools = []
        for server_name, session in self.sessions.items():
            result = await session.list_tools()
            for tool in result.tools:
                full_name = f"{server_name}__{tool.name}"
                func_def = {
                    "type": "function",
                    "function": {
                        "name": full_name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                    },
                }
                tools.append(func_def)
        return tools

    async def call_tool(self, full_name: str, arguments: dict) -> str:
        """Вызывает tool на соответствующем MCP-сервере."""
        server_name = self.tool_map.get(full_name)
        if not server_name:
            return f"Error: unknown tool '{full_name}'"

        original_name = full_name.split("__", 1)[1]
        session = self.sessions[server_name]

        result = await session.call_tool(original_name, arguments)
        parts = []
        for content in result.content:
            if hasattr(content, "text"):
                parts.append(content.text)
            else:
                parts.append(str(content))
        return "\n".join(parts)

    async def close(self):
        for session in self._streams:
            try:
                await session.__aexit__(None, None, None)
            except Exception:
                pass
        for ctx in self._contexts:
            try:
                await ctx.__aexit__(None, None, None)
            except Exception:
                pass


class OllamaChat:
    """Чат с Ollama через OpenAI-совместимый API."""

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.client = httpx.AsyncClient(timeout=120.0)

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        url = f"{self.base_url}/api/chat"
        resp = await self.client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()

    async def close(self):
        await self.client.aclose()


async def chat_loop(ollama: OllamaChat, mcp: MCPManager):
    tools = await mcp.get_tools_openai_format()
    if tools:
        print(f"\n[i] Доступно tools: {len(tools)}")
    else:
        print("\n[i] MCP tools не найдены, работаем без инструментов")

    messages: list[dict] = [
        {"role": "system", "content": "Ты — полезный ассистент. Используй доступные инструменты для выполнения задач пользователя. Отвечай на языке пользователя."}
    ]

    print("\nВведите сообщение (Ctrl+C для выхода):\n")

    while True:
        try:
            user_input = input(">>> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nВыход.")
            break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        try:
            response = await process_with_tools(ollama, mcp, messages, tools)
            print(f"\n{response}\n")
        except Exception as e:
            print(f"\n[!] Ошибка: {e}\n")


async def process_with_tools(
    ollama: OllamaChat,
    mcp: MCPManager,
    messages: list[dict],
    tools: list[dict],
    max_rounds: int = 10,
) -> str:
    """Обрабатывает сообщение, выполняя tool calls в цикле."""
    for _ in range(max_rounds):
        result = await ollama.chat(messages, tools if tools else None)
        msg = result.get("message", {})

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            content = msg.get("content", "")
            messages.append({"role": "assistant", "content": content})
            return content

        # Модель хочет вызвать tools
        messages.append(msg)

        for tc in tool_calls:
            func = tc.get("function", {})
            name = func.get("name", "")
            args = func.get("arguments", {})

            print(f"  [tool] {name}({json.dumps(args, ensure_ascii=False)[:200]})")

            tool_result = await mcp.call_tool(name, args)
            print(f"  [result] {tool_result[:200]}")

            messages.append({
                "role": "tool",
                "content": tool_result,
            })

    return "[!] Превышен лимит итераций tool calls"


async def main():
    parser = argparse.ArgumentParser(description="ollama-mcp bridge")
    parser.add_argument("--model", default="qwen3:4b", help="Модель Ollama (default: qwen3:4b)")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="URL Ollama")
    parser.add_argument("--config", default="mcp_config.json", help="Путь к конфигу MCP-серверов")
    args = parser.parse_args()

    print(f"ollama-mcp bridge")
    print(f"Модель: {args.model}")
    print(f"Ollama: {args.ollama_url}")
    print(f"Конфиг: {args.config}")
    print()

    mcp = MCPManager()
    ollama = OllamaChat(args.ollama_url, args.model)

    config_path = Path(args.config)
    if config_path.exists():
        await mcp.connect(str(config_path))
    else:
        print(f"[!] Конфиг {args.config} не найден, работаем без MCP-серверов")

    try:
        await chat_loop(ollama, mcp)
    finally:
        await mcp.close()
        await ollama.close()


if __name__ == "__main__":
    asyncio.run(main())
