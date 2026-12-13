"""Exercise streamed Qwen generation on the native resident HTTP server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import assets
from .plan import CONFIG
from .runtime import QwenTokenizer


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CHAT = "/v1/chat/completions"
PROMPTS = [
    [{"role": "user", "content": "What is 2+2? Reply only with the numeral."}],
    [{"role": "system", "content": "You are a helpful assistant."},
     {"role": "user", "content": "Translate 'good morning' to Spanish."}],
    [{"role": "user", "content": "Add the next letter. A, B, C,"}],
    [{"role": "user", "content": "Name the capital of France."}],
]


def get(base, path):
    with urlopen(base + path, timeout=30) as response:
        return json.load(response)


def request(base, messages, **opts):
    body = {"messages": messages, "model": MODEL, "max_tokens": 16, **opts}
    req = Request(base + CHAT, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urlopen(req, timeout=90)


def stream(base, messages):
    text, finish, response_id = "", None, None
    with request(base, messages, stream=True) as response:
        if not response.headers.get_content_type() == "text/event-stream":
            raise RuntimeError("expected SSE")
        done = False
        for raw in response:
            if not raw.startswith(b"data: "):
                continue
            event = raw[6:].strip()
            if event == b"[DONE]":
                done = True
                break
            payload = json.loads(event)
            response_id = payload["id"]
            choice = payload["choices"][0]
            text += choice["delta"].get("content", "")
            finish = choice["finish_reason"] or finish
    if not done or not response_id or not text or finish not in {"stop", "length"}:
        raise RuntimeError(f"incomplete stream for {messages[-1]}")
    return {"id": response_id, "text": text, "finish_reason": finish, "done": done}


def wait_for(base, condition, *, timeout=30, process=None):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"server exited with code {process.returncode}")
        try:
            status = get(base, "/kudapool/status")
            if condition(status):
                return status
        except (URLError, OSError):
            pass
        sleep(0.03)
    raise TimeoutError("resident server did not reach the expected state")


def reject(base, status, **opts):
    try:
        with request(base, PROMPTS[0], **opts):
            raise RuntimeError(f"expected HTTP {status}, request succeeded")
    except HTTPError as exc:
        if status != exc.code:
            raise
        return {"status": exc.code, "error": json.load(exc)["error"]}


def check_tokenizer(root, reference):
    model_path = root / assets.SOURCES["model"]["path"]
    tokenizer = QwenTokenizer(model_path)
    payload = json.dumps(PROMPTS)
    code = """
import json, sys
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
messages = json.load(sys.stdin)
print(json.dumps([tokenizer.apply_chat_template(m, tokenize=True, return_dict=False,
      add_generation_prompt=True) for m in messages]))
"""
    answer = subprocess.check_output(
        [str(reference), "-I", "-c", code, str(model_path)], input=payload, text=True,
        env={**os.environ, "HF_HUB_OFFLINE": "1"}, timeout=30,
    )
    got = [tokenizer.encode(tokenizer.chat(m)) for m in PROMPTS]
    if got != json.loads(answer):
        raise RuntimeError("native serving tokenizer differs from the pinned official template")
    return {"prompt_count": len(got), "token_counts": [len(x) for x in got]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--port", type=int, default=18083)
    args = parser.parse_args(argv)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data"))
    build = Path(os.environ.get("KUDAPOOL_BUILD", Path.home() / "kudapool-build"))
    tokenization = check_tokenizer(root, build / "venvs/reference/bin/python")
    base = f"http://127.0.0.1:{args.port}"
    command = [sys.executable, "-m", "kudapool", "serve", "--config", str(args.config),
               "--port", str(args.port)]
    with (output / "server.txt").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for(base, lambda x: x["healthy"], timeout=90, process=server)
            models = get(base, "/v1/models")
            if models["data"][0]["id"] != MODEL:
                raise RuntimeError("wrong served model")
            with ThreadPoolExecutor(max_workers=4) as pool:
                streams = list(pool.map(lambda m: stream(base, m), PROMPTS))
            if len({row["id"] for row in streams}) != 4:
                raise RuntimeError("duplicate request IDs")
            if not any(row["finish_reason"] == "stop" for row in streams):
                raise RuntimeError("none of the bounded greedy streams emitted EOS")
            invalid = [
                reject(base, 400, temperature=0.1), reject(base, 400, top_k=2),
                reject(base, 400, repetition_penalty=1.1), reject(base, 400, stop="stop"),
                reject(base, 400, max_tokens=2048), reject(base, 404, model="other"),
            ]
            status = get(base, "/kudapool/status")
            # Close after receiving both the assistant role and an emitted
            # token. Leave enough decode work for cancellation to matter.
            with request(base, PROMPTS[0], stream=True, max_tokens=1024, ignore_eos=True) as response:
                for raw in response:
                    if not raw.startswith(b"data: ") or raw[6:].strip() == b"[DONE]":
                        continue
                    message = json.loads(raw[6:])
                    if message["choices"][0]["delta"].get("content"):
                        break
            status_after = wait_for(base, lambda x: (x["cancelled"] > status["cancelled"] and
                                                    x["kv_pages_in_use"] == 0))
            with ExitStack() as sockets:
                for _ in range(4):
                    sockets.enter_context(request(base, PROMPTS[0], stream=True,
                                                  max_tokens=1024, ignore_eos=True))
                wait_for(base, lambda x: x["running"] == 4)
                for _ in range(64):
                    sockets.enter_context(request(base, PROMPTS[0], stream=True,
                                                  max_tokens=16, ignore_eos=True))
                queued = get(base, "/kudapool/status")
                if queued["waiting"] != 64:
                    raise RuntimeError("the four active streams did not hold the queue at capacity")
                overload = reject(base, 429, stream=True)
            drained = wait_for(base, lambda x: x["live_requests"] == x["kv_pages_in_use"] == 0)
            result = {"command": command, "model": MODEL, "tokenization": tokenization,
                      "streams": streams, "invalid": invalid,
                      "disconnect_cleanup": {"before": status, "after": status_after},
                      "overload": {"full": queued, "response": overload, "drained": drained}}
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    (output / "http_smoke.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
