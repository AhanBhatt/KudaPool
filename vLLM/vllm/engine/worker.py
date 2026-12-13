"""Single owner for native engine commands and request output."""

from concurrent.futures import Future
from queue import Empty, Full, Queue
from threading import Thread

from .llm_engine import QueueFull


class EngineWorker:
    """HTTP threads exchange host data with the CUDA-owning thread."""

    def __init__(self, make_engine):
        self.commands = Queue(maxsize=128)
        self.ready = Future()
        self.thread = Thread(target=self._run, args=(make_engine,), name="vllm-device-owner")
        self.thread.start()
        self.tokenizer = self.ready.result()

    def submit(self, rid, ids, params, prompt):
        accepted = Future()
        output = Queue(maxsize=1)  # latest cumulative result, even for a stalled client
        try:
            self.commands.put_nowait(("request", (rid, ids, params, prompt, output, accepted)))
        except Full:
            raise QueueFull("engine command queue is full") from None
        accepted.result()
        return output

    def abort_request(self, rid):
        self.commands.put(("abort", rid))

    def stats(self):
        result = Future()
        self.commands.put(("stats", result))
        return result.result()

    def close(self):
        if self.thread.is_alive():
            self.commands.put(("close", None))
            self.thread.join()

    @staticmethod
    def publish(output, value):
        try:
            output.get_nowait()
        except Empty:
            pass
        output.put_nowait(value)

    def _run(self, make_engine):
        try:
            engine, cleanup = make_engine()
        except Exception as exc:
            self.ready.set_exception(exc)
            return
        outputs = {}
        error = None
        counts = {"accepted": 0, "completed": 0, "cancelled": 0, "overload": 0}
        self.ready.set_result(engine.tokenizer)
        try:
            while True:
                # Bound the commands drained at each step to prevent
                # continuous intake from starving decode.
                for i in range(128):
                    try:
                        command, payload = self.commands.get(
                            block=i == 0 and not engine.has_unfinished_requests())
                    except Empty:
                        break
                    if command == "close":
                        return
                    if command == "request":
                        rid, ids, params, prompt, output, accepted = payload
                        try:
                            if error is not None:
                                raise RuntimeError("resident engine stopped after a device error")
                            engine.add_request(rid, ids, params, prompt_text=prompt)
                            outputs[rid] = output
                        except Exception as exc:
                            if isinstance(exc, QueueFull):
                                counts["overload"] += 1
                            accepted.set_exception(exc)
                        else:
                            counts["accepted"] += 1
                            accepted.set_result(None)
                    elif command == "abort":
                        engine.abort_request(payload)
                        output = outputs.pop(payload, None)
                        if output is not None:
                            counts["cancelled"] += 1
                            self.publish(output, None)
                    elif command == "stats":
                        try:
                            payload.set_result({
                                **counts,
                                "waiting": len(engine.scheduler.waiting),
                                "running": len(engine.scheduler.running),
                                "live_requests": len(outputs),
                                "kv_pages_in_use": engine.block_manager.num_used,
                                "healthy": error is None,
                            })
                        except Exception as exc:
                            payload.set_exception(exc)
                if engine.has_unfinished_requests():
                    try:
                        emitted = engine.step()
                        for out in emitted:
                            output = outputs[out.request_id]
                            self.publish(output, out)
                            if out.finished:
                                counts["completed"] += 1
                                del outputs[out.request_id]
                                del engine.requests[out.request_id]
                    except Exception as exc:
                        error = exc
                        for rid, output in list(outputs.items()):
                            self.publish(output, exc)
                            engine.abort_request(rid)
                            del outputs[rid]
        finally:
            for rid, output in outputs.items():
                self.publish(output, None)
                engine.abort_request(rid)
            cleanup()
