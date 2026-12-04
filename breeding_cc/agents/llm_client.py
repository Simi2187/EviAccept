"""Unified client for OpenAI-compatible chat APIs and local llama.cpp servers."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone

KEY_ENV = "BVG_API_KEY"
MAX_ATTEMPTS = 6     # transport retries per call (waits 10, 30, 90, 270, 810 s)
RETRY_WAIT_S = 10

# USD per 1M tokens, official DeepSeek price table (off-peak rates; peak rates are twice as high). Records
# written before 2026-10-09 used an outdated third-party listing (Flash 0.14/0.0028/0.28, Pro 0.435/0.003625/
# 0.87), so their cost_usd field understates the cost; the paper's cost is recomputed from the logged token
# usage with the official table. Local models cost nothing per token.
PRICES = {
    "deepseek-flash": {"input_miss": 0.15, "input_hit": 0.003, "output": 0.6},
    "deepseek-v4-pro": {"input_miss": 0.66, "input_hit": 0.022, "output": 1.98},
    # OpenAI list price for gpt-5.2 (cached input 0.175); reasoning tokens are billed as output.
    "gpt-5.2": {"input_miss": 1.75, "input_hit": 0.175, "output": 14.0},
    "gpt-5.2-high": {"input_miss": 1.75, "input_hit": 0.175, "output": 14.0},
    # list price for Claude Sonnet 5.5 ($2 in / $10 out); cached input is priced at the full input rate here
    # (upper bound; caching is negligible in this benchmark); thinking is billed as output
    "claude-sonnet-5.5": {"input_miss": 2.0, "input_hit": 2.0, "output": 10.0},
}


@dataclass(frozen=True)
class Endpoint:
    name: str
    base_url: str
    model: str
    needs_key: bool
    # OpenAI reasoning models: no temperature, max_completion_tokens instead of max_tokens,
    # and an explicit reasoning_effort (recorded in every log line).
    openai_reasoning: bool = False
    reasoning_effort: str | None = None
    key_env: str = KEY_ENV  # environment variable holding this endpoint's API key
    # reasoning effort sent as {"reasoning": {"effort": ...}}; temperature is then not sent, because
    # models with extended thinking accept only the default temperature.
    unified_reasoning: str | None = None


ENDPOINTS = {
    "deepseek-flash": Endpoint("deepseek-flash", "https://api.deepseek.com", "deepseek-flash", True),
    "deepseek-v4-pro": Endpoint("deepseek-v4-pro", "https://api.deepseek.com", "deepseek-v4-pro", True),
    # GPT-5.2 through an OpenAI-compatible endpoint (base URL from BVG_GPT_BASE_URL). Requests use the alias "gpt-5.2"; it
    # answers with the dated snapshot gpt-5.2-2025-12-11, which every log line records as returned_model.
    "gpt-5.2": Endpoint("gpt-5.2", os.environ.get("BVG_GPT_BASE_URL", "https://api.openai.com/v1"), "gpt-5.2", True,
                        openai_reasoning=True, reasoning_effort="medium", key_env="BVG_GPT_KEY"),
    # the same model at high reasoning effort (sensitivity check on the 65 discriminating episodes)
    "gpt-5.2-high": Endpoint("gpt-5.2-high", os.environ.get("BVG_GPT_BASE_URL", "https://api.openai.com/v1"),
                             "gpt-5.2", True, openai_reasoning=True, reasoning_effort="high",
                             key_env="BVG_GPT_KEY"),
    # Claude Sonnet 5.5 through an OpenAI-compatible chat-completions endpoint (base URL from BVG_CLAUDE_BASE_URL,
    # model id from BVG_CLAUDE_MODEL), reasoning effort medium (as for GPT-5.2). The model always reasons and
    # returned neither the reasoning text nor a reasoning-token count; billed completion tokens grow with the effort.
    "claude-sonnet-5.5": Endpoint("claude-sonnet-5.5", os.environ.get("BVG_CLAUDE_BASE_URL", ""),
                                  os.environ.get("BVG_CLAUDE_MODEL", "anthropic/claude-sonnet-5.5"),
                                  True, key_env="BVG_CLAUDE_KEY", unified_reasoning="medium"),
}
KEY_ENVS = {KEY_ENV} | {e.key_env for e in ENDPOINTS.values()}


def local_endpoint(name: str, port: int = 8080) -> Endpoint:
    """A model served by llama.cpp's llama-server on this machine."""
    return Endpoint(name, f"http://127.0.0.1:{port}/v1", name, False)


class APIUnavailable(RuntimeError):
    """The endpoint could not be reached or kept failing; the call has no answer to grade."""


class SecretLeak(RuntimeError):
    pass


class LLMClient:
    def __init__(self, log_path: pathlib.Path, timeout: float = 300.0):
        self.log_path = log_path
        self.timeout = timeout
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(env: str = KEY_ENV) -> str:
        key = os.environ.get(env)
        if not key:
            raise RuntimeError(f"environment variable {env} is not set")
        return key

    def _write_log(self, entry: dict) -> None:
        line = json.dumps(entry, ensure_ascii=False)
        for env in KEY_ENVS:
            key = os.environ.get(env)
            if key and key in line:
                raise SecretLeak("refusing to write a log line that contains an API key")
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def chat(self, endpoint: Endpoint, messages: list[dict], temperature: float = 0.0,
             max_tokens: int = 2048, seed: int | None = 20261005, json_mode: bool = False,
             thinking: bool | None = None, extra_body: dict | None = None, tag: str = "") -> dict:
        """thinking: None keeps the provider default (DeepSeek: on); True/False sets it explicitly.
        extra_body: server-specific fields, e.g. llama.cpp chat_template_kwargs for local models.
        Reasoning text is logged but must never be fed back into later turns."""
        body = {"model": endpoint.model, "messages": messages, "stream": False}
        if endpoint.openai_reasoning:
            body["max_completion_tokens"] = max_tokens
            if endpoint.reasoning_effort:
                body["reasoning_effort"] = endpoint.reasoning_effort
        elif endpoint.unified_reasoning:
            body["max_tokens"] = max_tokens
            body["reasoning"] = {"effort": endpoint.unified_reasoning}
        else:
            body["temperature"] = temperature
            body["max_tokens"] = max_tokens
        if seed is not None:
            body["seed"] = seed
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if thinking is not None and endpoint.needs_key:
            body["thinking"] = {"type": "enabled" if thinking else "disabled"}
        if extra_body:
            body.update(extra_body)
        headers = {"Content-Type": "application/json"}
        if endpoint.needs_key:
            headers["Authorization"] = f"Bearer {self._key(endpoint.key_env)}"
        url = endpoint.base_url.rstrip("/") + "/chat/completions"
        request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        # Transport failures are retried and never returned as an (empty) model answer: an empty
        # answer would be graded as the agent's invalid output. Every failed attempt is logged.
        for attempt in range(1, MAX_ATTEMPTS + 1):
            started = time.time()
            error, data, retryable = None, {}, False
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                # 307/308: a POST is not re-sent by urllib; observed transiently from the provider or a local proxy
                error, retryable = f"HTTP {exc.code} {exc.reason}", exc.code in (307, 308, 429) or exc.code >= 500
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException,
                    json.JSONDecodeError) as exc:
                error, retryable = f"{type(exc).__name__}: {exc}", True
            if error is None:
                break
            self._write_log({"time": datetime.now(timezone.utc).isoformat(), "tag": tag, "endpoint": endpoint.name,
                             "attempt": attempt, "error": error, "usage": {}, "cost_usd": 0.0,
                             "latency_s": round(time.time() - started, 3)})
            if not retryable or attempt == MAX_ATTEMPTS:
                raise APIUnavailable(f"{endpoint.name}: {error} (attempt {attempt})")
            time.sleep(RETRY_WAIT_S * 3 ** (attempt - 1))
        latency = round(time.time() - started, 3)

        usage = data.get("usage", {})
        text = data["choices"][0]["message"].get("content", "") if data.get("choices") else ""
        # reasoning text is returned as reasoning_content or reasoning, depending on the endpoint
        msg = data["choices"][0]["message"] if data.get("choices") else {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        finish_reason = data["choices"][0].get("finish_reason") if data.get("choices") else None
        cost = self._cost(endpoint.name, usage)
        entry = {
            "time": datetime.now(timezone.utc).isoformat(), "tag": tag, "endpoint": endpoint.name,
            "requested_model": endpoint.model, "returned_model": data.get("model"),
            "provider": data.get("provider"),  # serving backend, if the endpoint reports one
            "params": {k: body[k] for k in ("temperature", "max_tokens", "max_completion_tokens",
                                            "reasoning_effort", "reasoning") if k in body}
            | {"seed": seed, "json_mode": json_mode, "thinking": body.get("thinking", "provider_default"),
               "extra_body": extra_body or {}},
            "server_timings": data.get("timings"),
            "request_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
            "usage": usage, "cost_usd": cost, "latency_s": latency, "error": error,
            "finish_reason": finish_reason, "truncated": finish_reason == "length",
            "response": text, "reasoning": reasoning,
        }
        self._write_log(entry)
        return entry

    @staticmethod
    def _cost(name: str, usage: dict) -> float:
        price = PRICES.get(name)
        if not price or not usage:
            return 0.0
        # DeepSeek reports prompt_cache_hit_tokens; OpenAI reports prompt_tokens_details.cached_tokens
        hit = usage.get("prompt_cache_hit_tokens",
                        (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
        miss = usage.get("prompt_cache_miss_tokens", usage.get("prompt_tokens", 0) - hit)
        out = usage.get("completion_tokens", 0)
        return round((hit * price["input_hit"] + miss * price["input_miss"] + out * price["output"]) / 1e6, 6)

    def total_cost(self) -> float:
        if not self.log_path.exists():
            return 0.0
        return round(sum(json.loads(l)["cost_usd"] for l in self.log_path.read_text(encoding="utf-8").splitlines()), 6)
