"""LLMEngine — add_request / step / generate over the paged-KV scheduler.

Single-threaded by contract (the torch subset and KUDA contexts are not
thread safe); the OpenAI entrypoint serializes engine calls with a lock.
"""

from ..outputs import RequestOutput, CompletionOutput
from ..sampling import sample
from .block_manager import BlockManager
from .scheduler import Scheduler
from .sequence import Sequence, RUNNING


class QueueFull(RuntimeError):
    """The engine cannot admit another waiting request."""


class _Request:
    def __init__(self, request_id, prompt_text, prompt_ids, params):
        self.request_id = request_id
        self.prompt_text = prompt_text
        self.prompt_ids = list(prompt_ids)
        self.params = params
        self.seqs = []
        self.forked = False


class LLMEngine:

    def __init__(self, model, tokenizer, cache_cfg, sched_cfg):
        self.model = model
        self.resident = getattr(model, "is_resident", False)
        self.tokenizer = tokenizer
        num_blocks = cache_cfg.resolve_num_blocks(model.cfg)
        model.init_kv(num_blocks, cache_cfg.block_size)
        self.cache_capacity = num_blocks * cache_cfg.block_size
        self.block_manager = BlockManager(
            num_blocks, cache_cfg.block_size,
            enable_prefix_caching=cache_cfg.enable_prefix_caching,
            copy_block=model.copy_block)
        self.scheduler = Scheduler(self.block_manager, sched_cfg)
        self.requests = {}
        self._next_seq_id = 0
        self.last_schedule = []
        self.last_pages = []

    # -- request intake ------------------------------------------------------

    def add_request(self, request_id, prompt_ids, params, prompt_text=None):
        if request_id in self.requests:
            raise ValueError("duplicate request id %r" % request_id)
        if not prompt_ids:
            raise ValueError("empty prompt")
        if self.resident:
            if (params.n != 1 or params.temperature != 0 or params.top_p != 1 or
                    params.top_k != 0 or params.presence_penalty != 0 or
                    params.frequency_penalty != 0 or params.repetition_penalty != 1 or
                    any(params.stop)):
                raise ValueError("resident mode supports greedy n=1 without stop strings or penalties")
            if any(type(token) is not int or not 0 <= token < self.model.cfg.n_vocab
                   for token in prompt_ids):
                raise ValueError("input contains an invalid token ID")
            if len(prompt_ids) + params.max_tokens > min(self.model.cfg.ctx_len, self.cache_capacity):
                raise ValueError("prompt plus requested generation exceeds context or KV capacity")
        limit = self.scheduler.cfg.max_queued_requests
        if limit is not None and len(self.scheduler.waiting) >= limit:
            raise QueueFull("waiting request limit reached")
        if len(prompt_ids) > self.model.cfg.ctx_len:
            raise ValueError("prompt longer than model context")
        if len(prompt_ids) > self.cache_capacity:
            raise ValueError("prompt longer than the KV cache capacity "
                             "(%d tokens)" % self.cache_capacity)
        req = _Request(request_id, prompt_text, prompt_ids, params)
        seq = self._new_seq(request_id, prompt_ids, params, 0)
        req.seqs.append(seq)
        self.scheduler.add_sequence(seq)
        self.requests[request_id] = req
        return request_id

    def _new_seq(self, request_id, prompt_ids, params, index):
        self._next_seq_id += 1
        return Sequence(self._next_seq_id, request_id, prompt_ids, params,
                        index)

    def abort_request(self, request_id):
        req = self.requests.pop(request_id, None)
        if req is None:
            return
        for seq in req.seqs:
            if not seq.is_finished():
                self.scheduler.finish(seq, "abort")
        if self.resident:
            self.model.set_live_pages(self.block_manager.num_used)

    def has_unfinished_requests(self):
        return self.scheduler.has_unfinished()

    # -- one iteration -------------------------------------------------------

    def step(self):
        entries = self.scheduler.schedule()
        self.last_schedule = [
            {"request_id": e.seq.request_id, "stage": "prefill" if e.is_prefill else "decode",
             "tokens": len(e.token_ids), "position": e.positions[0],
             "pages": list(e.seq.block_table)}
            for e in entries
        ]
        self.last_pages = [
            {"request_id": seq.request_id, "pages": list(seq.block_table)}
            for seq in self.scheduler.running
        ]
        if not entries:
            if self.scheduler.has_unfinished():
                raise RuntimeError("scheduler stalled: requests pending "
                                   "but nothing schedulable")
            return []
        if self.resident:
            self.model.set_live_pages(self.block_manager.num_used)
            greedy = self.model.execute_greedy(entries)
        else:
            logits = self.model.execute(entries)
        touched = {}
        for i, e in enumerate(entries):
            seq = e.seq
            seq.recomputed_tokens += sum(pos < seq.recompute_until for pos in e.positions)
            seq.num_computed_tokens += len(e.token_ids)
            self.block_manager.cache_full_blocks(seq)
            if seq.num_computed_tokens < seq.prompt_len:
                continue        # chunked prefill still in flight
            tok = greedy[i] if self.resident else sample(logits.select(0, i), seq)
            seq.tokens.append(tok)
            req = self.requests[seq.request_id]
            touched[seq.request_id] = req
            self._maybe_fork(req, seq)
            self._check_finish(req, seq)
        if self.resident:
            self.model.set_live_pages(self.block_manager.num_used)
        return [self._output(req) for req in touched.values()]

    def _maybe_fork(self, req, seq):
        """n>1: after the shared prefill, fork siblings sharing KV blocks."""
        p = req.params
        if req.forked or p.n <= 1 or seq.index != 0:
            return
        if seq.num_computed_tokens != seq.prompt_len:
            return
        req.forked = True
        for index in range(1, p.n):
            child = self._new_seq(req.request_id, seq.orig_prompt_ids,
                                  p, index)
            child.tokens = list(seq.tokens)
            self.block_manager.fork(seq, child)
            child.status = RUNNING
            self.scheduler.running.append(child)
            req.seqs.append(child)

    def _check_finish(self, req, seq):
        p = seq.params
        out_ids = seq.output_ids
        reason = None
        tok = out_ids[-1]
        if self._is_eos(tok) and not p.ignore_eos:
            reason = "stop"
        elif len(out_ids) >= p.max_tokens:
            reason = "length"
        elif len(seq.tokens) >= self.cache_capacity:
            # the whole pool is this sequence's: no further token can
            # ever be computed (documented deviation: capacity caps
            # max_tokens instead of swapping)
            reason = "length"
        elif p.stop:
            text = self.tokenizer.decode(out_ids)
            if any(s in text for s in p.stop if s):
                reason = "stop"
        if reason is not None:
            self.scheduler.finish(seq, reason)

    def _is_eos(self, token):
        return (token in self.model.eos_ids if self.resident and self.model.eos_ids is not None
                else self.tokenizer.eos_id is not None and token == self.tokenizer.eos_id)

    def _completion(self, seq):
        p = seq.params
        out_ids = seq.output_ids
        text = self.tokenizer.decode(out_ids)
        if seq.finish_reason == "stop" and p.stop:
            cut = len(text)
            for s in p.stop:
                idx = text.find(s) if s else -1
                if idx >= 0:
                    cut = min(cut, idx)
            text = text[:cut]
        if seq.finish_reason == "stop" and out_ids and self._is_eos(out_ids[-1]):
            text = self.tokenizer.decode(out_ids[:-1])
        return CompletionOutput(seq.index, text, out_ids, seq.finish_reason)

    def _output(self, req):
        comps = [self._completion(s)
                 for s in sorted(req.seqs, key=lambda s: s.index)]
        return RequestOutput(req.request_id, req.prompt_text,
                             req.prompt_ids, comps)

    # -- offline convenience ---------------------------------------------------

    def generate(self, prompts, params, use_tqdm=False):
        """prompts: list of token-id lists; returns final RequestOutputs."""
        ids = []
        for i, prompt in enumerate(prompts):
            rid = "gen-%d-%d" % (self._next_seq_id, i)
            self.add_request(rid, prompt, params)
            ids.append(rid)
        finals = {}
        while self.has_unfinished_requests():
            for out in self.step():
                finals[out.request_id] = out
        results = []
        for rid in ids:
            out = finals.get(rid)
            if out is None:
                out = self._output(self.requests[rid])
            results.append(out)
            del self.requests[rid]
        return results
