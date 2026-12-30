import os
import re
import asyncio
import hashlib
import urllib.request
from pathlib import Path
from typing import Optional

import httpx
import sympy as sp
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI(title="RenderAI", version="1.2.0")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

# Tiny local GGUF model. It is downloaded to the instance's temporary disk on
# first general-chat request, not during deploy or health checks.
MODEL_URL = "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/c6f2d396a5faa22c9722908d47e8da81a5d8cebc/SmolLM2-135M-Instruct-Q4_K_M.gguf"
MODEL_SHA256 = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"
MODEL_PATH = Path("/tmp/renderai-smollm2-135m-q4km.gguf")
ENABLE_LOCAL_MODEL = os.getenv("ENABLE_LOCAL_MODEL", "false").lower() in ("1", "true", "yes", "on")
_local_model = None
_model_lock = asyncio.Lock()
_model_error: Optional[str] = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


class MathRequest(BaseModel):
    expression: str = Field(min_length=1, max_length=300)


def safe_sympy_expression(source: str):
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/^().=,\s]+", source) or "__" in source:
        raise ValueError("Use numbers, variables, and basic math operators only.")

    names = {
        "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "log": sp.log, "pi": sp.pi, "E": sp.E,
    }
    for name in re.findall(r"\b[a-zA-Z][a-zA-Z0-9_]*\b", source):
        if name not in names:
            names[name] = sp.Symbol(name)

    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations,
        implicit_multiplication_application, convert_xor,
    )
    transformations = standard_transformations + (
        implicit_multiplication_application, convert_xor,
    )
    return parse_expr(
        source,
        local_dict=names,
        global_dict={
            "__builtins__": {},
            "Integer": sp.Integer, "Float": sp.Float,
            "Rational": sp.Rational, "Symbol": sp.Symbol,
            "Add": sp.Add, "Mul": sp.Mul, "Pow": sp.Pow,
        },
        transformations=transformations,
        evaluate=True,
    )


def solve_math(source: str):
    if "=" in source:
        left, right = source.split("=", 1)
        equation = sp.Eq(safe_sympy_expression(left), safe_sympy_expression(right))
        symbols = sorted(equation.free_symbols, key=lambda item: item.name)
        if len(symbols) == 1:
            variable = symbols[0]
            answers = sp.solve(equation, variable)
            return {
                "kind": "equation",
                "steps": [
                    f"Start with: {sp.sstr(equation)}",
                    f"Move everything to one side: {sp.sstr(equation.lhs - equation.rhs)} = 0",
                    f"Solve for {variable}: {', '.join(map(sp.sstr, answers)) or 'no solution found'}",
                ],
                "answer": [sp.sstr(item) for item in answers],
            }
        return {"kind": "equation", "steps": [sp.sstr(equation)], "answer": sp.sstr(sp.solve(equation, symbols))}
    expression = safe_sympy_expression(source)
    simplified = sp.simplify(expression)
    return {
        "kind": "expression",
        "steps": [
            f"Original expression: {sp.sstr(expression)}",
            f"Simplify: {sp.sstr(simplified)}",
            f"Factored form: {sp.sstr(sp.factor(simplified))}",
        ],
        "answer": sp.sstr(simplified),
    }


def _download_and_load_model():
    global _model_error
    try:
        import llama_cpp
        if not MODEL_PATH.exists() or _sha256_file(MODEL_PATH) != MODEL_SHA256:
            partial = MODEL_PATH.with_suffix(".download")
            digest = hashlib.sha256()
            request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "RenderAI/1.2"})
            with urllib.request.urlopen(request, timeout=180) as response, open(partial, "wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != MODEL_SHA256:
                partial.unlink(missing_ok=True)
                raise RuntimeError("Downloaded model checksum did not match.")
            partial.replace(MODEL_PATH)

        model = llama_cpp.Llama(
            model_path=str(MODEL_PATH),
            n_ctx=256,
            n_threads=1,
            n_batch=32,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )
        _model_error = None
        return model
    except Exception as exc:
        _model_error = f"{type(exc).__name__}: {exc}"[:400]
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def get_local_model():
    global _local_model
    if _local_model is not None:
        return _local_model
    async with _model_lock:
        if _local_model is None:
            _local_model = await asyncio.to_thread(_download_and_load_model)
    return _local_model


async def ask_configured_model(message: str) -> Optional[str]:
    if not (LLM_BASE_URL and LLM_MODEL):
        return None
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": "You are RenderAI, a helpful assistant. Explain clearly and show math steps when useful."},
            {"role": "user", "content": message},
        ],
        "temperature": 0.2,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(f"{LLM_BASE_URL}/chat/completions", headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


@app.get("/", response_class=FileResponse)
def root():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/model-status")
def model_status():
    return {
        "engine": "llama.cpp",
        "model": "SmolLM2-135M-Instruct Q4_K_M",
        "loaded": _local_model is not None,
        "downloaded": MODEL_PATH.exists(),
        "error": _model_error,
    }


@app.post("/math")
def math_endpoint(request: MathRequest):
    try:
        return solve_math(request.expression)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not solve expression: {exc}")


@app.post("/chat")
async def chat(request: ChatRequest):
    message = request.message.strip()
    candidate = message
    for prefix in ("solve:", "solve ", "calculate:", "calculate "):
        if candidate.lower().startswith(prefix):
            candidate = candidate[len(prefix):].strip()
            break

    looks_like_math = bool(re.search(r"\d", candidate)) and bool(
        re.search(r"[=+*/^()-]|\b(solve|calculate|simplify|factor)\b", candidate, re.I)
    )
    if looks_like_math:
        try:
            return {"reply": "Here is the math result.", "math": solve_math(candidate), "mode": "sympy"}
        except Exception:
            pass

    greeting = message.lower().strip(" .,!?:;")
    if greeting in {"hi", "hello", "hey", "yo", "sup", "hiya", "good morning", "good afternoon", "good evening"}:
        return {"reply": "Hey! RenderAI is online. Ask me a math question, or try again when local AI is enabled.", "mode": "built-in-greeting"}

    try:
        configured_reply = await ask_configured_model(message)
        if configured_reply:
            return {"reply": configured_reply, "mode": "external-model"}
        if not ENABLE_LOCAL_MODEL:
            return {"reply": "The local AI model is paused to keep this 512 MB Render Free instance stable. Greetings and the math solver still work. General AI chat needs a larger runtime or an explicitly enabled model.", "mode": "local-model-disabled"}
        model = await get_local_model()
        result = await asyncio.to_thread(
            model.create_chat_completion,
            messages=[
                {"role": "system", "content": "You are RenderAI, a concise and helpful assistant. Be honest when unsure."},
                {"role": "user", "content": message},
            ],
            max_tokens=120,
            temperature=0.3,
        )
        reply = result["choices"][0]["message"]["content"].strip()
        return {"reply": reply or "The small model returned an empty response.", "mode": "local-smollm2-135m"}
    except Exception as exc:
        detail = _model_error or f"{type(exc).__name__}: {exc}"
        return {
            "reply": "The local AI model could not start on this Render instance. Your math solver is still available. Model error: " + detail,
            "mode": "local-model-unavailable",
        }
