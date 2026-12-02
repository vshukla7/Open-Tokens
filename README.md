# Open-Tokens

Open-Tokens is an **OpenAI-compatible multi-provider LLM orchestrator** written in Python (FastAPI). It routes chat completion requests across **Groq**, **NVIDIA NIM**, **Cloudflare Workers AI**, **OpenRouter (Free)**, and **Google Vertex AI / Gemini**, returning the standard OpenAI response along with **model name, cost (USD & INR), and latency (`latency_ms`)**.

## Features

- **OpenAI-Compatible API**: Drop-in `POST /v1/chat/completions` and `GET /v1/models` endpoints.
- **Smart Auto-Routing (`model="auto"`)**: Analyzes prompt complexity (`fast`, `reasoning`, `long-context`) and routes based on `user_tier` (`free`, `creator`, `studio`) with automatic fallback.
- **Explicit Model Selection**: Pass any supported model ID (e.g. `qwen/qwen3.8-27b`, `gemini-3.8-flash`, `nvidia/nemotron-3.5-lightning-30b-a3b`) to route directly.
- **Cost & Latency Telemetry**: Every response includes `opentokens` metadata with `model_used`, `provider_used`, `cost` (`usd`, `inr`, `is_free_quota`), and `latency_ms`.
- **Quota & Cooldown Tracking**: In-memory RPM/RPD/TPM tracking with automatic cooldown on rate limits (`429`) or repeated failures.

## Supported Providers & Models

| Provider | Fast Model | Reasoning Model | Free Quota |
| --- | --- | --- | --- |
| **Groq** | `qwen/qwen3.8-27b` | `openai/gpt-oss-120b` | Yes |
| **NVIDIA NIM** | `nvidia/nemotron-3.5-lightning-30b-a3b` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Yes |
| **Cloudflare Workers AI** | `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | Yes |
| **OpenRouter** | `nvidia/nemotron-3.5-super-vl:free` | `baidu/ernie-5.5-flash-preview:free` | Yes |
| **Google Vertex AI / Gemini** | `gemini-3.8-flash` | `gemini-4-hydrogen` | Paid |

## Quick Start

1. **Install dependencies**:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   # Add your API keys (GROQ_API_KEY, NVIDIA_API_KEY, GEMINI_API_KEY, etc.)
   ```

3. **Run the server**:
   ```bash
   python main.py
   ```
   The server starts at `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`).

## API Usage

### `POST /v1/chat/completions`

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Explain quicksort in 2 sentences."}],
    "user_tier": "free"
  }'
```

**Response**:
```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1733140000,
  "model": "qwen/qwen3.8-27b",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 14,
    "completion_tokens": 38,
    "total_tokens": 52
  },
  "opentokens": {
    "model_used": "qwen/qwen3.8-27b",
    "provider_used": "groq",
    "cost": {
      "usd": 0.0,
      "inr": 0.0,
      "is_free_quota": true
    },
    "latency_ms": 214.52,
    "routing_decision": {
      "user_tier": "free",
      "detected_complexity": "fast",
      "provider_used": "groq",
      "model_used": "qwen/qwen3.8-27b",
      "fallback_attempts": 0,
      "reason": "Auto-routed tier=free, complexity=fast"
    }
  }
}
```

## Running Tests

```bash
pytest -v
```
