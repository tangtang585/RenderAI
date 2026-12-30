import os
import re
from typing import Optional

import httpx
import sympy as sp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="RenderAI", version="1.0.0")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


class MathRequest(BaseModel):
    expression: str = Field(min_length=1, max_length=300)


def safe_sympy_expression(source: str):
    """Parse a small, allow-listed mathematical expression."""
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/^().=,\s]+", source):
        raise ValueError("Use only numbers, variables, and basic math operators.")
    if "__" in source:
        raise ValueError("Invalid expression.")

    names = {
        "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos,
        "tan": sp.tan, "log": sp.log, "pi": sp.pi, "E": sp.E,
    }
    for name in re.findall(r"\b[a-zA-Z][a-zA-Z0-9_]*\b", source):
        if name not in names:
            names[name] = sp.Symbol(name)

    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations, implicit_multiplication_application,
        convert_xor,
    )
    transformations = standard_transformations + (
        implicit_multiplication_application, convert_xor
    )
    return parse_expr(
        source,
        local_dict=names,
        global_dict={"__builtins__": {}, "Integer": sp.Integer,
                     "Float": sp.Float, "Rational": sp.Rational,
                     "Symbol": sp.Symbol},
        transformations=transformations,
        evaluate=True,
    )


def solve_math(source: str):
    if "=" in source:
        left, right = source.split("=", 1)
        lhs = safe_sympy_expression(left)
        rhs = safe_sympy_expression(right)
        equation = sp.Eq(lhs, rhs)
        symbols = sorted(equation.free_symbols, key=lambda s: s.name)
        if len(symbols) == 1:
            variable = symbols[0]
            answers = sp.solve(equation, variable)
            return {
                "kind": "equation",
                "steps": [
                    f"Start with: {sp.sstr(equation)}",
                    f"Move everything to one side: {sp.sstr(lhs - rhs)} = 0",
                    f"Solve for {variable}: {', '.join(map(sp.sstr, answers)) or 'no solution found'}",
                ],
                "answer": [sp.sstr(x) for x in answers],
            }
        return {"kind": "equation", "steps": [sp.sstr(equation)],
                "answer": sp.sstr(sp.solve(equation, symbols))}
    expr = safe_sympy_expression(source)
    simplified = sp.simplify(expr)
    factored = sp.factor(simplified)
    return {
        "kind": "expression",
        "steps": [
            f"Original expression: {sp.sstr(expr)}",
            f"Simplify: {sp.sstr(simplified)}",
            f"Factorized form: {sp.sstr(factored)}",
        ],
        "answer": sp.sstr(simplified),
    }


async def ask_configured_model(message: str) -> Optional[str]:
    if not (LLM_BASE_URL and LLM_MODEL):
        return None
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content":
             "You are a helpful assistant. Explain reasoning clearly and show math steps."},
            {"role": "user", "content": message},
        ],
        "temperature": 0.2,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{LLM_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


@app.get("/")
def root():
    return {
        "name": "RenderAI",
        "status": "online",
        "mode": "model-connected" if LLM_BASE_URL and LLM_MODEL else "free-math-mode",
        "endpoints": ["/health", "/chat", "/math"],
    }


@app.get("/health")
def health():
    return {"ok": True}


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
        re.search(r"[=+\-*/^()]|\b(solve|calculate|simplify|factor)\b", candidate, re.I)
    )
    if looks_like_math:
        try:
            result = solve_math(candidate)
            return {
                "reply": "Here is the symbolic math result.",
                "math": result,
                "mode": "sympy",
            }
        except Exception:
            pass

    try:
        model_reply = await ask_configured_model(message)
        if model_reply:
            return {"reply": model_reply, "mode": "external-model"}
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Model provider error: {exc}")

    return {
        "reply": (
            "RenderAI is running in free math mode. I can solve supported equations "
            "and simplify expressions at /math. General-purpose AI chat needs an "
            "LLM endpoint configured with LLM_BASE_URL and LLM_MODEL; this free "
            "Render instance does not have enough memory to host a useful LLM itself."
        ),
        "mode": "free-math-mode",
    }
