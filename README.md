# RenderAI

A small FastAPI backend for Render's free web-service tier.

## Included
- `/health`: health check
- `/math`: symbolic simplification and single-variable equation solving with SymPy
- `/chat`: math-first chat endpoint; optionally forwards general chat to an OpenAI-compatible model endpoint

## Free Render mode
The free Render instance has 512 MB RAM, so this project does not bundle a local LLM. Without model environment variables, it runs in honest math-only mode.

## Deploy
1. Push this folder to a GitHub repository.
2. In Render, choose **New + > Blueprint** and select the repository, or create a Python Web Service manually.
3. Use build command: `pip install -r requirements.txt`
4. Use start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Choose the Free instance.

## Test
- `GET /health`
- `POST /math` with JSON: `{"expression":"2*x + 4 = 10"}`
- `POST /chat` with JSON: `{"message":"solve 2*x + 4 = 10"}`

Interactive API docs are available at `/docs`.

## Optional model connection
To enable general AI chat, configure an OpenAI-compatible inference service:
- `LLM_BASE_URL`: provider base URL, without `/chat/completions`
- `LLM_MODEL`: exact model identifier
- `LLM_API_KEY`: provider key, if required

Do not commit real API keys. Add them only in Render's Environment settings.
