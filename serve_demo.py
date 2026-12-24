"""FastAPI inference demo for a local merged model or OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from evaluate import call_openai_compatible
from prepare_dataset import SYSTEM_PROMPT
from schemas import validate_audit_json

AuditBackend = Callable[[str], str]


class InferenceError(RuntimeError):
    """Raised when an inference backend cannot produce a response."""


class AuditRequest(BaseModel):
    contract_text: str = Field(..., min_length=1)


class AuditResponse(BaseModel):
    valid: bool
    audit: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    latency_ms: float


class RateLimiter:
    """Thread-safe in-memory per-client sliding-window request limiter."""

    def __init__(self, limit: int, window_seconds: int) -> None:
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("Rate limit and window duration must be positive.")
        self.limit = limit
        self.window_seconds = window_seconds
        self.requests: Dict[str, Deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()
        self.last_cleanup = 0.0

    def allow(self, client_id: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self.lock:
            if now - self.last_cleanup >= self.window_seconds:
                for known_client in list(self.requests):
                    client_requests = self.requests[known_client]
                    while client_requests and client_requests[0] <= cutoff:
                        client_requests.popleft()
                    if not client_requests:
                        del self.requests[known_client]
                self.last_cleanup = now

            client_requests = self.requests[client_id]
            while client_requests and client_requests[0] <= cutoff:
                client_requests.popleft()
            if len(client_requests) >= self.limit:
                return False
            client_requests.append(now)
            return True


def create_app(
    backend: Optional[AuditBackend],
    rate_limit: int = 60,
    window_seconds: int = 60,
) -> FastAPI:
    app = FastAPI(title="Contract Auditor Demo")
    limiter = RateLimiter(rate_limit, window_seconds)

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {
            "status": "ok" if backend is not None else "unconfigured",
            "backend": "configured" if backend is not None else "none",
        }

    @app.post("/audit", response_model=AuditResponse)
    def audit(payload: AuditRequest, request: Request):
        started = time.perf_counter()
        client_id = request.client.host if request.client else "unknown"
        if not limiter.allow(client_id):
            return JSONResponse(
                status_code=429,
                content=AuditResponse(
                    valid=False,
                    error="Rate limit exceeded.",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                ).model_dump(),
            )
        if backend is None:
            return JSONResponse(
                status_code=503,
                content=AuditResponse(
                    valid=False,
                    error="Inference backend is not configured.",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                ).model_dump(),
            )

        try:
            raw_output = backend(payload.contract_text)
        except InferenceError as exc:
            return JSONResponse(
                status_code=502,
                content=AuditResponse(
                    valid=False,
                    error=str(exc),
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                ).model_dump(),
            )
        audit_obj, error = validate_audit_json(raw_output)
        return AuditResponse(
            valid=error is None and audit_obj is not None,
            audit=audit_obj.model_dump(mode="json") if audit_obj is not None else None,
            error=error,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    return app


def create_proxy_backend(
    base_url: str,
    api_key: str,
    model: str,
    timeout: int,
) -> AuditBackend:
    def generate(contract_text: str) -> str:
        try:
            return call_openai_compatible(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=SYSTEM_PROMPT,
                contract_text=contract_text,
                timeout=timeout,
            )[0]
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise InferenceError(f"OpenAI-compatible inference failed: {exc}") from exc

    return generate


def load_local_backend(model_path: Path, max_new_tokens: int) -> AuditBackend:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        device_map="auto",
        torch_dtype="auto",
    )
    model.eval()

    def generate(contract_text: str) -> str:
        try:
            model_inputs = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Audit this contract excerpt:\n\n{contract_text}"},
                ],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            model_inputs = {key: value.to(model.device) for key, value in model_inputs.items()}
            with torch.inference_mode():
                output_ids = model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            prompt_length = model_inputs["input_ids"].shape[-1]
            return tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=True)
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise InferenceError(f"Local model inference failed: {exc}") from exc

    return generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the contract auditor inference demo.")
    backend_group = parser.add_mutually_exclusive_group(required=True)
    backend_group.add_argument("--model-path", type=Path, help="Local merged Hugging Face model directory.")
    backend_group.add_argument("--base-url", type=str, help="OpenAI-compatible endpoint base URL.")
    parser.add_argument("--model", type=str, default=None, help="Model name for --base-url.")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--rate-limit", type=int, default=60, help="Requests per client per window.")
    parser.add_argument("--rate-window-seconds", type=int, default=60)
    args = parser.parse_args()

    if args.base_url and not args.model:
        parser.error("--model is required when using --base-url.")
    if args.timeout <= 0 or args.max_new_tokens <= 0:
        parser.error("--timeout and --max-new-tokens must be positive.")
    if args.rate_limit <= 0 or args.rate_window_seconds <= 0:
        parser.error("--rate-limit and --rate-window-seconds must be positive.")

    if args.model_path:
        backend = load_local_backend(args.model_path, args.max_new_tokens)
    else:
        backend = create_proxy_backend(
            args.base_url,
            os.getenv(args.api_key_env, "local-dev-key"),
            args.model,
            args.timeout,
        )

    import uvicorn

    uvicorn.run(
        create_app(backend, args.rate_limit, args.rate_window_seconds),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
