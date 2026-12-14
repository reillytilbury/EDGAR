"""Shared chat-completions transport with a spend ledger and model allowlist."""

import asyncio
import base64
import contextlib
import contextvars
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from edgar_study.upstream import code_key

BASE_URL = "https://opencode.ai/inference/go/openai/v1"
MUSE_URL = "https://api.meta.ai/v1"
ENDPOINTS = {"go": BASE_URL, "muse": MUSE_URL}
USER_AGENT = "edgar-deepseek/0.1"
SPEND_CAP_USD = 9.50
STORED_KEY_VARIABLE = "opencode_key"

# Set by wrappers around the upstream call sites, so each request records its role.
role = contextvars.ContextVar("role", default="unknown")


class BudgetExhausted(RuntimeError):
    pass


def load_key(provider="go"):
    if provider == "muse":
        from dotenv import dotenv_values

        if path := os.getenv("MUSE_API_KEY_FILE"):
            return Path(path).read_text().strip()
        key = os.getenv("MUSE_API_KEY")
        if not key and (dotenv := os.getenv("MUSE_DOTENV")):
            key = dotenv_values(dotenv).get("MUSE_API_KEY")
        if not key:
            raise RuntimeError("Set MUSE_API_KEY_FILE, MUSE_API_KEY or MUSE_DOTENV.")
        return key
    path = os.environ.get("OPENCODE_API_KEY_FILE")
    if path:
        return Path(path).read_text().strip()
    key = os.environ.get("OPENCODE_API_KEY") or os.environ.get(STORED_KEY_VARIABLE)
    if not key:
        raise RuntimeError("Set OPENCODE_API_KEY_FILE (preferred), OPENCODE_API_KEY or opencode_key.")
    return key


def headers(key):
    return {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}


def fetch_models(key, provider="go"):
    """The provider's model list, keyed by model ID."""
    listing = (
        httpx.get(f"{ENDPOINTS[provider]}/models", headers=headers(key), timeout=30).raise_for_status().json()
    )
    return {entry["id"]: entry for entry in listing["data"]}


def is_free(entry):
    price = entry["cost"]["text"]
    return price["input"]["price"] == 0 and price["output"]["price"] == 0


def list_cost(usage):
    """List-equivalent USD for one response's `usage` object."""
    return float((usage.get("opencode") or {}).get("list_cost") or usage.get("cost") or 0.0)


class Ledger:
    """Append-only record of list-equivalent spend, shared by every run."""

    def __init__(self, path, cap=SPEND_CAP_USD):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cap = cap
        self.total = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                self.total += json.loads(line)["usd"]

    def check(self):
        if self.total >= self.cap:
            raise BudgetExhausted(f"Spend ledger at ${self.total:.4f} reached cap ${self.cap:.2f}.")

    def add(self, usd, **meta):
        self.total += usd
        with self.path.open("a") as stream:
            stream.write(json.dumps({"usd": usd, "time": time.time(), **meta}) + "\n")


class ChatClient:
    retry_delay_s = 5.0

    def __init__(
        self,
        run_dir,
        ledger,
        session_id,
        allowed_models,
        allow_paid=False,
        max_concurrency=16,
        max_tokens=32_000,
        timeout_s=600,
        *,
        provider="go",
    ):
        self.calls_path = Path(run_dir) / ("muse_calls.jsonl" if provider == "muse" else "api_calls.jsonl")
        self.calls_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger
        self.session_id = session_id
        self.allowed_models = set(allowed_models)
        self.allow_paid = allow_paid
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.queued = 0
        self.blocked_s = 0.0
        self.max_tokens = max_tokens
        self._http = httpx.AsyncClient(
            base_url=ENDPOINTS[provider],
            timeout=timeout_s,
            headers={**headers(load_key(provider)), "x-opencode-session": session_id},
        )

    async def chat(
        self,
        model,
        prompt,
        temperature=None,
        effort=None,
        img_bytes=None,
        *,
        images=(),
        history=(),
        **meta,
    ):
        """Return the reply text, or None on failure (upstream scores None as a failed program)."""
        if model not in self.allowed_models and not self.allow_paid:
            raise BudgetExhausted(f"{model} is not a free model; pass --allow-paid to use it.")
        self.ledger.check()
        attachments = tuple(images)
        if img_bytes is not None:
            if attachments:
                raise ValueError("Use either img_bytes or images, not both.")
            attachments = (img_bytes,)
        content = prompt
        if attachments:
            content = [
                {"type": "text", "text": prompt},
                *[
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64.b64encode(data).decode()}"},
                    }
                    for data in attachments
                ],
            ]
        body = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.max_tokens,
        }
        for previous_reply, instruction in history:
            body["messages"].extend(
                [{"role": "assistant", "content": previous_reply}, {"role": "user", "content": instruction}]
            )
        if temperature is not None:
            body["temperature"] = temperature
        if effort:
            body["reasoning_effort"] = effort
        record = {
            "role": role.get(),
            "model": model,
            "reasoning_effort": effort,
            "temperature": temperature,
            **meta,
            "image": bool(attachments),
            "image_count": len(attachments),
            "prompt_sha256": code_key(prompt),
        }

        for attempt in (1, 2):
            async with self._slot():
                started, blocked_at_start = time.time(), self.blocked_s
                try:
                    response = await self._http.post("/chat/completions", json=body)
                    payload: Any
                    status, payload = response.status_code, response.json()
                except (httpx.HTTPError, ValueError) as error:
                    status, payload = None, {"error": f"{type(error).__name__}: {error}"}
                finished, blocked = time.time(), self.blocked_s - blocked_at_start
            usage = payload.get("usage") or {}
            self.ledger.add(list_cost(usage), model=model, role=record["role"], session=self.session_id)
            choice: Any = (payload.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or None
            self._log(
                {
                    **record,
                    "attempt": attempt,
                    "status": status,
                    "latency_s": round(finished - started, 3),
                    "blocked_s": round(blocked, 3),
                    "served_model": payload.get("model"),
                    "usage": usage,
                    "finish_reason": choice.get("finish_reason"),
                    "content_chars": len(text or ""),
                    "error": None if status == 200 else str(payload.get("error", payload))[:500],
                }
            )
            if status == 200:
                return text
            retry = status is None or status >= 500 or (status == 429 and "quota" not in str(payload).lower())
            if not retry or attempt == 2:
                return None
            await asyncio.sleep(self.retry_delay_s)

    @contextlib.asynccontextmanager
    async def _slot(self):
        """Hold one of the concurrent-request slots, counting requests that wait for one."""
        self.queued += 1
        try:
            await self.semaphore.acquire()
        finally:
            self.queued -= 1
        try:
            yield
        finally:
            self.semaphore.release()

    def _log(self, row):
        with self.calls_path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    async def close(self):
        await self._http.aclose()


class GoClient(ChatClient):
    def __init__(self, run_dir, ledger, session_id, free_models, *args, **kwargs):
        super().__init__(run_dir, ledger, session_id, free_models, *args, **kwargs)
