"""Start and stop a llama.cpp server for one local GGUF model (pinned build b11399)."""
from __future__ import annotations

import os
import pathlib
import subprocess
import time
import urllib.request
from contextlib import contextmanager

ROOT = pathlib.Path(__file__).resolve().parents[2]
# Overridable for another machine (e.g. the CUDA 13.4 build of the same release b11399 on an RTX 5090);
# the build and GPU actually used are recorded in each server log.
SERVER = pathlib.Path(os.environ.get("BVG_LLAMA_SERVER",
                                     ROOT / "tools" / "llama.cpp" / "b11399" / "llama-server.exe"))
MODELS_DIR = pathlib.Path(os.environ.get("BVG_MODELS_DIR", ROOT / "models"))
PORT = 8080
# 16384 in the S5 pilot; the benchmark prompts need 32768 (runs/model_probe/benchmark_prompt_tokens.json).
# Any value other than the frozen one must be recorded.
CONTEXT = int(os.environ.get("BVG_CONTEXT", 16384))

# Thinking is off for local models (agreed experiment setting); gpt-oss uses low reasoning effort.
EXTRA_BODY = {
    "qwen3": {"chat_template_kwargs": {"enable_thinking": False}},
    "gpt-oss": {"chat_template_kwargs": {"reasoning_effort": "low"}},
}


def extra_body_for(model_stem: str) -> dict | None:
    return next((v for k, v in EXTRA_BODY.items() if model_stem.lower().startswith(k)), None)


def _healthy(proc: subprocess.Popen, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


@contextmanager
def serve(model_stem: str, log_dir: pathlib.Path, context: int = CONTEXT):
    model = MODELS_DIR / f"{model_stem}.gguf"
    if not model.exists():
        raise FileNotFoundError(model)
    log_dir.mkdir(parents=True, exist_ok=True)
    log = (log_dir / f"server_{model_stem}.log").open("w", encoding="utf-8")
    # Layers on the GPU: all by default; a model too large for the GPU at the frozen context keeps its weights
    # and cache precision and runs some layers on the CPU instead (BVG_NGL, recorded in the server log).
    proc = subprocess.Popen([str(SERVER), "-m", str(model), "-ngl", os.environ.get("BVG_NGL", "999"), "-c", str(context),
                             "--port", str(PORT), "--jinja", "--seed", "20261005"],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        if not _healthy(proc, timeout=300):
            raise RuntimeError(f"llama-server failed to start for {model_stem}; see {log.name}")
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        time.sleep(3)
