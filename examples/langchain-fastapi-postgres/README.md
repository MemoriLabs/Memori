# Memori + LangChain + FastAPI + PostgreSQL

A small single-user API example showing Memori's existing LangChain integration
with PostgreSQL-backed storage.

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- Docker Compose, or another PostgreSQL server
- An OpenAI API key

## Run locally

1. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. In PowerShell:

   ```powershell
   Copy-Item .env.example .env
   ```
2. Start the example PostgreSQL database:

   ```bash
   docker compose up -d
   ```

   To use another PostgreSQL instance, update
   `DATABASE_CONNECTION_STRING` in `.env`.
3. Install dependencies and start the API:

   ```bash
   uv sync
   uv run python main.py
   ```

The API listens on `http://127.0.0.1:8000`. Memori creates its storage schema
on startup.

## Try it

Send a message to the API:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"My favorite color is blue.\"}"
```

Then ask about it:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"What is my favorite color?\"}"
```

In PowerShell, use `Invoke-RestMethod`:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat `
  -ContentType "application/json" `
  -Body '{"message":"My favorite color is blue."}'

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat `
  -ContentType "application/json" `
  -Body '{"message":"What is my favorite color?"}'
```

The API returns the model response as JSON. Memori processes augmentation in
the background, so a newly stated fact may not be available to recall
immediately.

This is intentionally a single-user demo with a fixed Memori entity and
process. Do not use it as-is for a multi-user service: production applications
must isolate attribution and session state between users.

## Run the tests

The tests use mock model and Memori objects; they do not need PostgreSQL or API
credentials:

```bash
uv run pytest
```

Stop the local database when finished:

```bash
docker compose down
```
