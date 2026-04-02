# ollama-mcp

Мост между локальной Ollama и MCP-серверами.

Позволяет использовать любые MCP-серверы как инструменты (tools) для моделей Ollama с поддержкой function calling.

## Требования

- Python 3.10+
- Ollama запущена локально (`ollama serve`)
- Модель с поддержкой tools (например, `qwen3.5:4b`)

## Установка

```bash
pip install -r requirements.txt
```

## Настройка

Отредактируйте `mcp_config.json` — укажите MCP-серверы:

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    }
  }
}
```

## Запуск

```bash
python main.py
```

Или с параметрами:

```bash
python main.py --model qwen3:4b --ollama-url http://localhost:11434 --config mcp_config.json
```

## Как это работает

1. Запускает MCP-серверы по конфигу (stdio transport)
2. Получает список tools от каждого MCP-сервера
3. Конвертирует их в формат OpenAI function calling
4. Отправляет в Ollama вместе с сообщением пользователя
5. Если модель вызывает tool — перенаправляет вызов в MCP-сервер
6. Возвращает результат модели для финального ответа
