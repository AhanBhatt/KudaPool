"""OpenAI-compatible HTTP entrypoint for the EwokOS vLLM subset.

    python3 -m vllm.entrypoints.openai.api_server --model PATH [--port 8080]

(EwokOS execs only ELF images -- no /bin/sh, no shebang -- so the module
form above is the entrypoint, exactly as upstream vLLM is launched.)

Routes: GET /v1/models, POST /v1/completions, POST /v1/chat/completions
(the latter two honour "stream": true as SSE).  stdlib
http.server.ThreadingHTTPServer: HTTP threads only parse/serialize; a
single global lock serializes every engine step because the torch subset
and KUDA contexts are single-threaded.  The lock is held per step (not
per request), so concurrent requests still share one continuous-batching
scheduler and interleave their decode tokens.
"""

import argparse
import itertools
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty
from types import SimpleNamespace

from ... import LLM
from ...engine.llm_engine import QueueFull
from . import protocol

_llm = None
_mu = threading.Lock()
_model_id = "vllm"
_created = 0
_worker = None
_request_ids = itertools.count()
_resident_fields = frozenset({
    "model", "prompt", "messages", "stream", "n", "temperature", "top_p",
    "top_k", "max_tokens", "stop", "seed", "presence_penalty",
    "frequency_penalty", "repetition_penalty", "ignore_eos",
})


class _HTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer whose server_bind skips getsockname()/getfqdn().

    The EwokOS socket layer implements neither getsockname nor ephemeral
    bind(port 0), yet the stdlib TCPServer.server_bind calls getsockname and
    HTTPServer.server_bind calls getfqdn.  The entrypoint always binds a
    concrete host:port, so keep the configured address instead of querying
    it back.  On a full libc this is equivalent to the stdlib behavior.
    """

    request_queue_size = 128

    def server_bind(self):
        if self.allow_reuse_address:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(self.server_address)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


def _drive(rid, on_step=None, output=None, disconnected=None):
    """Step the shared engine until rid finishes; return its RequestOutput.

    on_step(out) (SSE only) is invoked outside the lock with the cumulative
    output after each step; raising from it aborts the request (client
    disconnect).  Returns None if the request was aborted elsewhere.
    """
    if output is not None:
        while True:
            try:
                out = output.get(timeout=0.25)
            except Empty:
                if disconnected is not None and disconnected():
                    _worker.abort_request(rid)
                    return None
                continue
            if isinstance(out, Exception):
                raise RuntimeError("resident engine request failed") from out
            if out is None:
                return None
            if on_step is not None:
                on_step(out)
            if out.finished:
                return out
    eng = _llm.llm_engine
    while True:
        with _mu:
            if eng.has_unfinished_requests():
                eng.step()
            req = eng.requests.get(rid)
            if req is None:
                return None
            out = eng._output(req)
            done = out.finished
        if on_step is not None:
            on_step(out)
        if done:
            with _mu:
                eng.requests.pop(rid, None)
            return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # buffered writer: EwokOS send() can short-write, BufferedWriter loops
    wbufsize = -1
    server_version = "ewokos-vllm/0.1"

    def log_message(self, fmt, *args):
        pass

    # -- wire helpers -------------------------------------------------------
    def _json(self, obj, status=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _error(self, err):
        self._json(err.body(), err.status)

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise protocol.ApiError("invalid JSON body")
        if not isinstance(body, dict):
            raise protocol.ApiError("body must be a JSON object")
        return body

    def _sse_open(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, obj):
        self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def _sse_done(self):
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _disconnected(self):
        # Used only by the native worker path. A readable socket with
        # no byte to peek means the peer disconnected while waiting.
        try:
            return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except BlockingIOError:
            return False
        except OSError:
            return True

    # -- routes -------------------------------------------------------------
    def do_GET(self):
        if self.path == "/v1/models":
            self._json(protocol.model_list(_model_id, _created))
        elif self.path == "/kudapool/status" and _worker is not None:
            self._json(_worker.stats())
        else:
            self._error(protocol.ApiError("unknown route %s" % self.path,
                                          404, "invalid_request_error"))

    def do_POST(self):
        if self.path == "/v1/completions":
            self._completion(chat=False)
        elif self.path == "/v1/chat/completions":
            self._completion(chat=True)
        else:
            self._error(protocol.ApiError("unknown route %s" % self.path,
                                          404, "invalid_request_error"))

    def _completion(self, chat):
        try:
            body = self._read_body()
            if _worker is not None:
                if body.get("model", _model_id) != _model_id:
                    raise protocol.ApiError("unknown model", 404, "invalid_request_error")
                if body.keys() - _resident_fields:
                    raise protocol.ApiError("unsupported resident fields %s" %
                                            sorted(body.keys() - _resident_fields))
                body.setdefault("temperature", 0)
            params = protocol.sampling_params(body)
            if chat:
                msgs = protocol.chat_messages(body)
                prompt = _llm.tokenizer.chat(msgs, add_generation_prompt=True)
            else:
                prompt = protocol.completion_prompt(body)
            ids = _llm.tokenizer.encode(
                prompt, add_bos=_llm.tokenizer.bos_id is not None)
            stream = bool(body.get("stream", False))
            rid = ("chatcmpl-%d-%d" if chat else "cmpl-%d-%d") % (
                int(time.time() * 1000), next(_request_ids))
            output = None
            if _worker is not None:
                output = _worker.submit(rid, ids, params, prompt)
            else:
                with _mu:
                    _llm.llm_engine.add_request(rid, ids, params, prompt_text=prompt)
        except protocol.ApiError as e:
            self._error(e)
            return
        except ValueError as e:
            self._error(protocol.ApiError(str(e)))
            return
        except QueueFull as e:
            self._error(protocol.ApiError(str(e), 429, "rate_limit_error"))
            return
        except RuntimeError as e:
            self._error(protocol.ApiError(str(e), 503, "server_error"))
            return

        if stream:
            self._stream(chat, rid, ids, output)
        else:
            try:
                out = _drive(rid, output=output, disconnected=self._disconnected)
            except RuntimeError as e:
                self._error(protocol.ApiError(str(e), 503, "server_error"))
                return
            if out is None:
                self._error(protocol.ApiError("request aborted", 500))
                return
            if chat:
                resp = protocol.chat_response(rid, _model_id, _created,
                                              ids, out.outputs)
            else:
                resp = protocol.completion_response(rid, _model_id, _created,
                                                    ids, out.outputs)
            self._json(resp)

    def _stream(self, chat, rid, ids, output=None):
        sent = {}

        def on_step(out):
            for c in out.outputs:
                prev = sent.get(c.index, 0)
                text = c.text
                if output is not None and c.finish_reason is None:
                    text = text.rstrip("\ufffd")
                delta = text[prev:]
                sent[c.index] = len(text)
                if not delta and c.finish_reason is None:
                    continue
                if chat:
                    d = {"content": delta} if delta else {}
                    self._sse(protocol.chat_chunk(rid, _model_id, _created,
                                                  c.index, d,
                                                  c.finish_reason))
                else:
                    self._sse(protocol.completion_chunk(
                        rid, _model_id, _created, c.index, delta,
                        c.finish_reason))
        try:
            self._sse_open()
            if chat:
                self._sse(protocol.chat_chunk(rid, _model_id, _created, 0,
                                              {"role": "assistant", "content": ""}, None))
            try:
                out = _drive(rid, on_step, output, self._disconnected)
            except RuntimeError as e:
                self._sse(protocol.ApiError(str(e), 503, "server_error").body())
                self._sse_done()
                return
            if out is not None:
                self._sse_done()
        except OSError:
            if _worker is not None:
                _worker.abort_request(rid)
            else:
                with _mu:
                    _llm.llm_engine.abort_request(rid)
            return


def serve_resident(make_engine, host, port, model_id):
    """Use the same HTTP protocol with a single resident engine owner."""
    global _llm, _model_id, _created, _worker
    from ...engine.worker import EngineWorker

    _worker = EngineWorker(make_engine)
    _llm = SimpleNamespace(tokenizer=_worker.tokenizer)
    _model_id, _created = model_id, int(time.time())
    try:
        with _HTTPServer((host, port), Handler) as srv:
            print(f"vllm openai server: model={model_id} device=resident listening on {host}:{port}", flush=True)
            srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _worker.close()
        _worker = None
    return 0


def main(argv=None):
    global _llm, _model_id, _created
    ap = argparse.ArgumentParser(prog="vllm.entrypoints.openai.api_server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--num-blocks", type=int, default=None)
    ap.add_argument("--enable-prefix-caching", action="store_true")
    args = ap.parse_args(argv)
    _llm = LLM(args.model, device=args.device,
               max_num_seqs=args.max_num_seqs, num_blocks=args.num_blocks,
               enable_prefix_caching=args.enable_prefix_caching)
    _model_id = args.served_model_name or args.model
    _created = int(time.time())
    srv = _HTTPServer((args.host, args.port), Handler)
    print("vllm openai server: model=%s device=%s listening on %s:%d"
          % (_model_id, args.device, args.host, args.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
