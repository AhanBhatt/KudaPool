/* AArch64 guest executable using the pinned upstream fixture and logits. */
#include "device_backend.h"
#include "device_memory.h"
#include "tiny_fixture.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "fixture %d: %s (%s)\n", __LINE__, #x, torch_last_error()); exit(1); } } while (0)

typedef struct {
    torch_allocation id;
    torch_dptr ptr;
    size_t bytes;
} buffer;

static torch_arena *arena;
static buffer owners[64];
static int owned;

static buffer allocate(const void *raw, size_t bytes, torch_mem_category category)
{
    buffer b = {.bytes = bytes};
    CHECK(owned < 64 && torch_arena_alloc(arena, bytes, category, &b.id) == 0);
    CHECK(torch_arena_pointer(arena, b.id, 0, bytes, &b.ptr) == 0);
    if (raw)
        CHECK(torch_arena_h2d(arena, b.id, 0, raw, bytes) == 0);
    owners[owned++] = b;
    return b;
}

static void upload_ints(buffer b, const int *ids, int n)
{
    CHECK(torch_arena_h2d(arena, b.id, 0, ids, (size_t)n * sizeof(int)) == 0);
}

static void launch(const char *name, int blocks, int threads, void **args)
{
    CHECK(torch_backend_launch(name, blocks, threads, args, NULL) == 0);
}

static void linear(buffer x, buffer w, buffer out, int rows, int inputs, int outputs)
{
    int grid = rows <= 4 ? (rows * outputs + 7) / 8 : (rows + 15) / 16 * ((outputs + 63) / 64);
    torch_dptr bias = 0;
    void *args[] = {&x.ptr, &w.ptr, &bias, &out.ptr, &rows, &outputs, &inputs};
    launch("resident_linear", grid, 256, args);
}

static void norm(buffer x, buffer w, buffer out, int rows)
{
    int width = TINY_EMBD;
    float eps = TINY_EPS;
    void *args[] = {&x.ptr, &w.ptr, &out.ptr, &width, &eps};
    launch("resident_rms", rows, 128, args);
}

static void residual(buffer x, buffer r, int rows)
{
    int n = rows * TINY_EMBD;
    void *args[] = {&x.ptr, &r.ptr, &x.ptr, &n};
    launch("vec_add", (n + 255) / 256, 256, args);
}

static void rotate(buffer x, buffer c, buffer s, buffer positions, int rows, int heads)
{
    int width = TINY_HEAD_DIM, pair = 1;
    void *args[] = {&x.ptr, &c.ptr, &s.ptr, &positions.ptr, &rows, &heads, &width, &pair};
    launch("resident_rope", (rows * width * heads / 2 + 127) / 128, 128, args);
}

int main(void)
{
    const torch_device_info *info = torch_backend_info();
    CHECK(info && !strcmp(info->backend, "sim"));
    torch_arena_startup open;
    CHECK(torch_arena_open(2 * 1024 * 1024, &arena, &open) == 0);
    enum { PAGE = 16, PAGES = TINY_CTX / PAGE, WIDTH = TINY_HEAD_DIM * TINY_KV_HEADS };
    int page = PAGE, width = WIDTH, pages = PAGES, head_dim = TINY_HEAD_DIM;
    int words = TINY_VOCAB, hidden = TINY_EMBD, heads = TINY_HEADS, kv_heads = TINY_KV_HEADS;
    int physical[PAGES];
    int requests[TINY_PROMPT_LEN] = {0};
    for (int i = 0; i < PAGES; ++i)
        physical[i] = PAGES - i - 1;
    buffer w[TINY_TENSORS];
    for (int i = 0; i < TINY_TENSORS; ++i)
        w[i] = allocate(tiny_weights[i].data, tiny_weights[i].count * sizeof(float), TORCH_MEM_WEIGHTS);

    size_t act = TINY_PROMPT_LEN * TINY_EMBD * sizeof(float);
    size_t wide = TINY_PROMPT_LEN * TINY_FF * sizeof(float);
    size_t kv = TINY_PROMPT_LEN * WIDTH * sizeof(float);
    buffer h = allocate(NULL, act, TORCH_MEM_WORKSPACE);
    buffer x = allocate(NULL, act, TORCH_MEM_WORKSPACE);
    buffer r = allocate(NULL, act, TORCH_MEM_WORKSPACE);
    buffer q = allocate(NULL, act, TORCH_MEM_WORKSPACE);
    buffer att = allocate(NULL, act, TORCH_MEM_WORKSPACE);
    buffer k = allocate(NULL, kv, TORCH_MEM_WORKSPACE);
    buffer v = allocate(NULL, kv, TORCH_MEM_WORKSPACE);
    buffer gate = allocate(NULL, wide, TORCH_MEM_WORKSPACE);
    buffer up = allocate(NULL, wide, TORCH_MEM_WORKSPACE);
    buffer last = allocate(NULL, TINY_EMBD * 4, TORCH_MEM_WORKSPACE);
    buffer logits = allocate(NULL, TINY_VOCAB * 4, TORCH_MEM_WORKSPACE);
    buffer sampled = allocate(NULL, 4, TORCH_MEM_METADATA);
    buffer tokens = allocate(NULL, sizeof(tiny_prompt), TORCH_MEM_METADATA);
    buffer positions = allocate(NULL, sizeof(tiny_prompt), TORCH_MEM_METADATA);
    buffer slots = allocate(NULL, sizeof(tiny_prompt), TORCH_MEM_METADATA);
    buffer request_ids = allocate(requests, sizeof(requests), TORCH_MEM_METADATA);
    buffer table = allocate(physical, sizeof(physical), TORCH_MEM_METADATA);
    buffer last_id = allocate(NULL, 4, TORCH_MEM_METADATA);
    buffer cosine = allocate(tiny_cos, sizeof(tiny_cos), TORCH_MEM_METADATA);
    buffer sine = allocate(tiny_sin, sizeof(tiny_sin), TORCH_MEM_METADATA);
    buffer keys[TINY_LAYERS], vals[TINY_LAYERS];
    for (int l = 0; l < TINY_LAYERS; ++l) {
        keys[l] = allocate(NULL, TINY_CTX * WIDTH * 4, TORCH_MEM_KV);
        vals[l] = allocate(NULL, TINY_CTX * WIDTH * 4, TORCH_MEM_KV);
    }
    int next = 0;
    for (int step = 0; step < TINY_STEPS; ++step) {
        int rows = step ? 1 : TINY_PROMPT_LEN;
        int absolute = step ? TINY_PROMPT_LEN + step - 1 : 0;
        int pos[TINY_PROMPT_LEN], physical_slots[TINY_PROMPT_LEN];
        for (int i = 0; i < rows; ++i) {
            pos[i] = absolute + i;
            physical_slots[i] = physical[pos[i] / PAGE] * PAGE + pos[i] % PAGE;
        }
        int end = rows - 1;
        upload_ints(tokens, step ? &next : tiny_prompt, rows);
        upload_ints(positions, pos, rows);
        upload_ints(slots, physical_slots, rows);
        upload_ints(last_id, &end, 1);
        void *lookup[] = {&w[0].ptr, &tokens.ptr, &h.ptr, &rows, &hidden};
        launch("resident_gather", (rows * hidden + 127) / 128, 128, lookup);
        for (int l = 0; l < TINY_LAYERS; ++l) {
            buffer *layer = w + 3 + l * 9;
            norm(h, layer[0], x, rows);
            linear(x, layer[2], q, rows, hidden, hidden);
            linear(x, layer[3], k, rows, hidden, width);
            linear(x, layer[4], v, rows, hidden, width);
            rotate(q, cosine, sine, positions, rows, heads);
            rotate(k, cosine, sine, positions, rows, kv_heads);
            void *append[] = {&keys[l].ptr, &vals[l].ptr, &k.ptr, &v.ptr, &slots.ptr, &rows, &width};
            launch("resident_append", (rows * width + 127) / 128, 128, append);
            float scale = 1.0f / sqrtf(head_dim);
            void *attention[] = {&q.ptr, &keys[l].ptr, &vals[l].ptr, &positions.ptr, &request_ids.ptr,
                                 &table.ptr, &att.ptr, &heads, &kv_heads, &head_dim, &page, &pages, &scale};
            launch("resident_attention", rows * heads, 128, attention);
            linear(att, layer[5], r, rows, hidden, hidden);
            residual(h, r, rows);
            norm(h, layer[1], x, rows);
            linear(x, layer[6], gate, rows, hidden, TINY_FF);
            linear(x, layer[7], up, rows, hidden, TINY_FF);
            int count = rows * TINY_FF;
            void *activate[] = {&gate.ptr, &up.ptr, &count};
            launch("resident_swiglu", (count + 127) / 128, 128, activate);
            linear(gate, layer[8], r, rows, TINY_FF, hidden);
            residual(h, r, rows);
        }
        norm(h, w[1], x, rows);
        int one = 1;
        void *gather[] = {&x.ptr, &last_id.ptr, &last.ptr, &one, &hidden};
        launch("resident_gather", (hidden + 127) / 128, 128, gather);
        linear(last, w[2], logits, 1, hidden, words);

        float values[TINY_VOCAB];
        CHECK(torch_arena_d2h(arena, values, logits.id, 0, sizeof(values)) == 0);
        for (int i = 0; i < TINY_VOCAB; ++i)
            CHECK(isfinite(values[i]) && fabsf(values[i] - tiny_logits[step][i]) <= 0.001f);
        void *greedy[] = {&logits.ptr, &sampled.ptr, &words};
        launch("resident_greedy", 1, 128, greedy);
        CHECK(torch_arena_d2h(arena, &next, sampled.id, 0, sizeof(next)) == 0);
        CHECK(next == tiny_expected[step]);
        printf("tiny fixture step %d token %d matched\n", step, next);
    }
    while (owned)
        CHECK(torch_arena_free(arena, owners[--owned].id) == 0);
    CHECK(torch_arena_close(arena) == 0);
    CHECK(torch_backend_close() == 0);
    puts("KudaPool EwokOS tiny prefill and decode passed");
    return 0;
}
