"""Resident FP32 decoder over the host CUDA or KUDA arena."""

from array import array
from copy import copy
from math import cos, prod, sin
import os
from time import perf_counter_ns

import _torch
import torch

from .device_ranges import device_range

WORKSPACE = 2
METADATA = 3
KV = 1


def part(view, offset, size):
    handle, start, capacity = view
    if offset < 0 or size <= 0 or offset > capacity or size > capacity - offset:
        raise ValueError("view is outside its arena allocation")
    return handle, start + offset, size


def merge_ranges(views):
    """Combine only intersecting or adjacent byte ranges of one allocation."""
    result = []
    for handle, off, size in sorted(views):
        if result and handle == result[-1][0] and off <= result[-1][1] + result[-1][2]:
            _, start, prev_size = result[-1]
            result[-1] = handle, start, max(start + prev_size, off + size) - start
        else:
            result.append((handle, off, size))
    return result


def rows_view(view, rows, width):
    return part(view, 0, rows * width * 4)


def grid(count, block=128):
    return (count + block - 1) // block


def integer_bytes(values):
    return array("i", values).tobytes()


class ResidentModel:
    """One arena and one owner thread for the entire model lifecycle."""

    is_resident = True

    def __init__(self, model_cfg, weights, settings, plan, mode="resident"):
        if mode not in {"resident", "eager"}:
            raise ValueError("mode must be resident or eager")
        if not plan["accepted"]:
            raise ValueError("; ".join(plan["rejection_reasons"]))
        if model_cfg.qk_norm or model_cfg.rope_style not in {"pair", "neox"}:
            raise ValueError("unsupported resident architecture")
        if (_torch._backend_info()["backend"] != settings["backend"] or
                array("i").itemsize != 4 or array("f").itemsize != 4):
            raise RuntimeError("unexpected resident backend or native element ABI")
        self.cfg = copy(model_cfg)
        self.cfg.ctx_len = settings["context_tokens"]
        self.mode = mode
        self.device = "kuda"
        self.block_size = settings["page_tokens"]
        self.active = settings["max_active_requests"]
        self.max_rows = settings["max_token_rows_per_step"]
        self.max_pages = (self.cfg.ctx_len + self.block_size - 1) // self.block_size
        self.row_width = self.cfg.n_head_kv * self.cfg.head_dim
        self.page_bytes = self.block_size * self.row_width * 4
        self.num_blocks = plan["kv"]["pages"]
        self.layer_bytes = self.num_blocks * self.page_bytes
        self.block_bytes = 2 * self.cfg.n_layers * self.page_bytes
        self.weights = {}
        self.w = {}
        self.views = {}
        self.allocations = []
        self.shadow = {}
        self.kernel_ms = 0.0
        self.last_step = None
        self.eos_ids = None
        self.opened = False
        self.profiling = os.environ.get("KUDAPOOL_PROFILE") == "1"

        if self.block_bytes != plan["kv"]["bytes_per_page"]:
            raise ValueError("KV plan differs from the loaded model dimensions")
        self.validate_weights(weights, plan)
        self.startup = _torch._arena_open(plan["arena_reserved_bytes"])
        self.opened = True
        try:
            with device_range("weight upload", self.profiling):
                self.load_weights(weights)
            self.kv = self.reserve(plan["kv"]["reserved_bytes"], KV)
            _torch._arena_zero(self.kv)
            for category, label in ((WORKSPACE, "workspace"), (METADATA, "metadata")):
                layout = plan[label]
                backing = self.reserve(layout["reserved_bytes"], category, layout["required_bytes"])
                for name, region in layout["regions"].items():
                    self.views[name] = part(backing, region["offset_bytes"], region["payload_bytes"])
            self.load_rope()
            ledger = _torch._arena_stats()
            if ledger["live_aligned_bytes"] != plan["required_reserved_payload_and_alignment_bytes"]:
                raise RuntimeError("live arena allocation differs from the memory plan")
            self.load_stats = ledger
        except BaseException:
            with device_range("initialization failure", self.profiling):
                self.close()
            raise

    def validate_weights(self, weights, plan):
        c = self.cfg
        e, v, ff, kv = c.n_embd, c.n_vocab, c.n_ff, self.row_width
        expected = {"embed_tokens.weight": (v, e), "norm.weight": (e,)}
        for layer in range(c.n_layers):
            prefix = f"layers.{layer}."
            expected.update({
                prefix + "input_layernorm.weight": (e,),
                prefix + "post_attention_layernorm.weight": (e,),
                prefix + "self_attn.o_proj.weight": (e, c.n_head * c.head_dim),
                prefix + "mlp.gate_proj.weight": (ff, e),
                prefix + "mlp.up_proj.weight": (ff, e),
                prefix + "mlp.down_proj.weight": (e, ff),
            })
            for name, width in (("q_proj", c.n_head * c.head_dim),
                                ("k_proj", kv), ("v_proj", kv)):
                expected[prefix + f"self_attn.{name}.weight"] = (width, e)
                if c.qkv_bias:
                    expected[prefix + f"self_attn.{name}.bias"] = (width,)
        if not c.tie_embeddings or "lm_head.weight" in weights:
            expected["lm_head.weight"] = (v, e)
        if set(weights) != set(expected):
            raise ValueError(f"Weight names differ from required decoder tensors: {sorted(set(weights) ^ set(expected))}")
        for name, shape in expected.items():
            tensor = weights[name]
            if tensor.shape != shape or tensor.dtype != torch.float32:
                raise ValueError(f"unexpected shape or dtype for {name}")
        if (sum(prod(shape) * 4 for shape in expected.values()) != plan["weights"]["unique_fp32_bytes"] or
                len(expected) != plan["weights"]["unique_storages"]):
            raise ValueError("loaded FP32 weight census differs from the memory plan")

    def load_weights(self, weights):
        for name, tensor in weights.items():
            self.weights[name] = tensor
            view = _torch._resident_weight(tensor)
            self.w[name] = view
            if self.mode == "eager":
                self.shadow[view[0]] = tensor._bytes()
        if "lm_head.weight" not in self.w:
            self.w["lm_head.weight"] = self.w["embed_tokens.weight"]

    def reserve(self, size, category, used=None):
        handle = _torch._arena_alloc(size, category)
        self.allocations.append(handle)
        if self.mode == "eager":
            self.shadow[handle] = bytearray(size if used is None else used)
        return handle, 0, size

    def upload(self, view, raw):
        if self.mode == "eager":
            handle, offset, size = view
            memoryview(self.shadow[handle])[offset:offset + size] = raw
        _torch._arena_upload(view, raw)

    def load_rope(self):
        d = self.cfg.head_dim
        tables = [array("f"), array("f")]
        factors = [self.cfg.rope_theta ** (-2.0 * i / d) for i in range(d // 2)]
        for p in range(self.cfg.ctx_len):
            tables[0].extend(cos(p * f) for f in factors)
            tables[1].extend(sin(p * f) for f in factors)
        for name, data in zip(("cos", "sin"), tables, strict=True):
            self.upload(self.views[name], data.tobytes())

    def close(self):
        if not self.opened:
            return
        _torch._arena_set_kv_used(0)
        while self.allocations:
            _torch._arena_free(self.allocations[-1])
            self.allocations.pop()
        for tensor in self.weights.values():
            _torch._resident_drop(tensor)
        self.w.clear()
        self.weights.clear()
        self.shadow.clear()
        _torch._arena_close()
        self.opened = False

    def init_kv(self, num_blocks, block_size):
        if (num_blocks, block_size) != (self.num_blocks, self.block_size):
            raise ValueError("scheduler geometry differs from the reserved KV pool")

    def set_live_pages(self, count):
        _torch._arena_set_kv_used(count * self.block_bytes)

    def allocation_map(self):
        names = {span[0]: name for name, span in self.w.items() if name != "lm_head.weight"}
        names.setdefault(self.w["lm_head.weight"][0], "lm_head.weight")
        names.update(zip(self.allocations, ("paged KV", "workspace", "metadata"), strict=True))
        return sorted(
            [dict(_torch._arena_offset(handle), allocation_id=handle, name=name)
             for handle, name in names.items()],
            key=lambda row: row["offset_bytes"],
        )

    def kv_layer(self, layer, value):
        return part(self.kv, (layer + int(value) * self.cfg.n_layers) * self.layer_bytes,
                    self.layer_bytes)

    def copy_block(self, src, dst):
        if not (0 <= src < self.num_blocks and 0 <= dst < self.num_blocks and src != dst):
            raise ValueError("invalid COW page IDs")
        for layer in range(self.cfg.n_layers):
            for value in (False, True):
                pool = self.kv_layer(layer, value)
                read = part(pool, src * self.page_bytes, self.page_bytes)
                write = part(pool, dst * self.page_bytes, self.page_bytes)
                if self.mode == "eager":
                    self.to_device(read)
                _torch._arena_copy(write, read)
                if self.mode == "eager":
                    self.to_shadow(write)

    def to_device(self, view):
        h, off, n = view
        _torch._arena_upload(view, memoryview(self.shadow[h])[off:off + n])

    def to_shadow(self, view):
        h, off, n = view
        if self.profiling:
            with device_range("eager host read", True):
                memoryview(self.shadow[h])[off:off + n] = _torch._arena_download(view)
        else:
            memoryview(self.shadow[h])[off:off + n] = _torch._arena_download(view)

    def read_result(self, view):
        if self.mode == "resident":
            with device_range("explicit host read", self.profiling):
                return _torch._arena_download(view)
        h, off, n = view
        return bytes(memoryview(self.shadow[h])[off:off + n])

    def launch(self, name, blocks, args, reads=(), writes=()):
        if self.mode == "eager":
            for view in merge_ranges(reads):
                self.to_device(view)
        if self.profiling and name in {"resident_append", "resident_attention"}:
            with device_range("KV append" if name == "resident_append" else "paged attention", True):
                self.kernel_ms += _torch._arena_launch(name, blocks, args)
        else:
            self.kernel_ms += _torch._arena_launch(name, blocks, args)
        if self.mode == "eager":
            for view in merge_ranges(writes):
                self.to_shadow(view)

    def metadata(self, entries):
        if not 0 < len(entries) <= self.active:
            raise ValueError("invalid resident batch size")
        ids, positions, slots, seq_ids, last, table = [], [], [], [], [], []
        ranges = []
        for i, entry in enumerate(entries):
            count = len(entry.token_ids)
            if (not count or count != len(entry.positions) or count != len(entry.slots) or
                    any(not 0 <= token < self.cfg.n_vocab for token in entry.token_ids) or
                    entry.positions != list(range(entry.positions[0], entry.positions[0] + count)) or
                    not 0 <= entry.positions[0] <= entry.positions[-1] < self.cfg.ctx_len):
                raise ValueError("invalid resident token or position metadata")
            page_count = entry.positions[-1] // self.block_size + 1
            pages = entry.seq.block_table[:page_count]
            if (len(pages) != page_count or len(set(pages)) != page_count or
                    any(not 0 <= b < self.num_blocks for b in pages)):
                raise ValueError("invalid resident page table")
            packed_slots = []
            for pos, (block, off) in zip(entry.positions, entry.slots, strict=True):
                if pages[pos // self.block_size] != block or pos % self.block_size != off:
                    raise ValueError("KV slot differs from the page table")
                packed_slots.append(block * self.block_size + off)
            ids.extend(entry.token_ids)
            positions.extend(entry.positions)
            slots.extend(packed_slots)
            seq_ids.extend([i] * count)
            last.append(len(ids) - 1)
            table.extend(pages)
            table.extend([-1] * (self.max_pages - page_count))
            for p, block in enumerate(pages):
                rows = min(self.block_size, entry.positions[-1] + 1 - p * self.block_size)
                ranges.append((block * self.page_bytes, rows * self.row_width * 4))
        if len(ids) > self.max_rows or len(slots) != len(set(slots)):
            raise ValueError("scheduled rows exceed workspace or alias a live KV write")
        metadata = {}
        fields = {"tokens": ids, "positions": positions, "slots": slots, "row_requests": seq_ids,
                  "last_rows": last, "pages": table}
        for name, values in fields.items():
            span = part(self.views[name], 0, len(values) * 4)
            metadata[name] = span
            self.upload(span, integer_bytes(values))
        metadata["page_reads"] = [
            part(metadata["pages"], i * self.max_pages * 4,
                 (entry.positions[-1] // self.block_size + 1) * 4)
            for i, entry in enumerate(entries)]
        return len(ids), metadata, ids, positions, slots, last, ranges

    def linear(self, x, name, y, rows, inputs, outputs, bias=None):
        w = self.w[name]
        b = self.w.get(bias)
        blocks = grid(rows * outputs, 8) if rows <= 4 else grid(rows, 16) * grid(outputs, 64)
        self.launch("resident_linear", blocks, (x, w, b, y, rows, outputs, inputs),
                    (x, w, b) if b else (x, w), (y,))

    def norm(self, x, name, out, rows):
        w = self.w[name]
        self.launch("resident_rms", rows, (x, w, out, self.cfg.n_embd, self.cfg.rms_eps),
                    (x, w), (out,))

    def forward(self, entries, logits_only=False):
        if not self.opened:
            raise RuntimeError("resident model is closed")
        c = self.cfg
        e, hd, h, hk, ff = c.n_embd, c.head_dim, c.n_head, c.n_head_kv, c.n_ff
        kv = self.row_width
        start = perf_counter_ns()
        before = _torch._arena_stats()
        self.kernel_ms = 0.0
        rows, meta, ids, positions, slots, last, kv_reads = self.metadata(entries)
        sizes = {"hidden": e, "residual": e, "normalized": e, "query": h * hd,
                 "attention": h * hd, "key": kv, "value": kv, "gate": ff, "up": ff}
        views = {name: rows_view(self.views[name], rows, size) for name, size in sizes.items()}
        hidden, res, norm, q, att = (views[n] for n in ("hidden", "residual", "normalized",
                                                        "query", "attention"))
        key, value, gate, up = (views[n] for n in ("key", "value", "gate", "up"))
        embedding = self.w["embed_tokens.weight"]
        embedding_reads = [part(embedding, i * e * 4, e * 4) for i in set(ids)]
        self.launch("resident_gather", grid(rows * e), (embedding, meta["tokens"], hidden, rows, e),
                    (*embedding_reads, meta["tokens"]), (hidden,))
        angles = (self.views["cos"], self.views["sin"])
        angle_reads = [part(table, p * (hd // 2) * 4, hd * 2)
                       for p in set(positions) for table in angles]
        for l in range(c.n_layers):
            pre = f"layers.{l}."
            self.norm(hidden, pre + "input_layernorm.weight", norm, rows)
            for name, dest, width in (("q_proj", q, h * hd), ("k_proj", key, kv),
                                      ("v_proj", value, kv)):
                proj = pre + f"self_attn.{name}."
                self.linear(norm, proj + "weight", dest, rows, e, width, proj + "bias")
            for x, nheads in ((q, h), (key, hk)):
                self.launch("resident_rope", grid(rows * nheads * hd // 2),
                            (x, *angles, meta["positions"], rows, nheads, hd,
                             int(c.rope_style == "pair")),
                            (x, *angle_reads, meta["positions"]), (x,))
            pk, pv = self.kv_layer(l, False), self.kv_layer(l, True)
            writes = [part(pool, s * kv * 4, kv * 4) for s in slots for pool in (pk, pv)]
            self.launch("resident_append", grid(rows * kv),
                        (pk, pv, key, value, meta["slots"], rows, kv),
                        (key, value, meta["slots"]), writes)
            reads = [part(pool, off, size) for off, size in kv_reads for pool in (pk, pv)]
            self.launch("resident_attention", rows * h,
                        (q, pk, pv, meta["positions"], meta["row_requests"], meta["pages"], att,
                         h, hk, hd, self.block_size, self.max_pages, hd ** -0.5),
                        (q, *reads, meta["positions"], meta["row_requests"], *meta["page_reads"]),
                        (att,))
            self.linear(att, pre + "self_attn.o_proj.weight", res, rows, h * hd, e)
            self.launch("vec_add", grid(rows * e, 256), (hidden, res, hidden, rows * e),
                        (hidden, res), (hidden,))
            self.norm(hidden, pre + "post_attention_layernorm.weight", norm, rows)
            self.linear(norm, pre + "mlp.gate_proj.weight", gate, rows, e, ff)
            self.linear(norm, pre + "mlp.up_proj.weight", up, rows, e, ff)
            self.launch("resident_swiglu", grid(rows * ff), (gate, up, rows * ff),
                        (gate, up), (gate,))
            self.linear(gate, pre + "mlp.down_proj.weight", res, rows, ff, e)
            self.launch("vec_add", grid(rows * e, 256), (hidden, res, hidden, rows * e),
                        (hidden, res), (hidden,))

        self.norm(hidden, "norm.weight", norm, rows)
        count = len(entries)
        final_hidden = rows_view(self.views["last_hidden"], count, e)
        logits = rows_view(self.views["logits"], count, c.n_vocab)
        hidden_reads = [part(norm, i * e * 4, e * 4) for i in last]
        self.launch("resident_gather", grid(count * e),
                    (norm, meta["last_rows"], final_hidden, count, e),
                    (*hidden_reads, meta["last_rows"]), (final_hidden,))
        self.linear(final_hidden, "lm_head.weight", logits, count, e, c.n_vocab)
        if logits_only:
            result = self.read_result(logits)
        else:
            greedy = rows_view(self.views["greedy_ids"], count, 1)
            self.launch("resident_greedy", count, (logits, greedy, c.n_vocab), (logits,), (greedy,))
            result = array("i", self.read_result(greedy)).tolist()

        after = _torch._arena_stats()
        self.last_step = {"rows": rows, "entries": count, "cuda_event_ms": self.kernel_ms,
                          "host_elapsed_ns": perf_counter_ns() - start,
                          "memory_before": before, "memory_after": after}
        return result

    def execute_greedy(self, entries):
        if self.profiling:
            with device_range("prefill" if any(e.is_prefill for e in entries) else "decode", True):
                return self.forward(entries)
        return self.forward(entries)

    def execute_logits(self, entries):
        return self.forward(entries, logits_only=True)
