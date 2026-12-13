/* Execute the resident module ABI on an independently checked FP32 workload. */
#include "device_backend.h"
#include "device_memory.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s failed (%s)\n", __FILE__, __LINE__, #expr, torch_last_error()); \
        exit(1); \
    } \
} while (0)

typedef struct {
    torch_allocation id;
    torch_dptr ptr;
} buffer;

static torch_arena *arena;
static size_t matches;

static buffer upload(const void *host, size_t size)
{
    buffer b;
    CHECK(torch_arena_alloc(arena, size, TORCH_MEM_WORKSPACE, &b.id) == 0);
    CHECK(torch_arena_pointer(arena, b.id, 0, size, &b.ptr) == 0);
    if (host)
        CHECK(torch_arena_h2d(arena, b.id, 0, host, size) == 0);
    return b;
}

static void readback(void *host, buffer b, size_t size)
{
    CHECK(torch_arena_d2h(arena, host, b.id, 0, size) == 0);
}

static void release(buffer b)
{
    CHECK(torch_arena_free(arena, b.id) == 0);
}

static void near(float got, double expected, double tol)
{
    CHECK(isfinite(got));
    if (fabs((double)got - expected) > tol) {
        fprintf(stderr, "FP32 mismatch after %zu checks (got %.9g expected %.12g)\n",
                matches, got, expected);
        exit(1);
    }
    ++matches;
}

static void gather(void)
{
    float w[17 * 9], out[5 * 9];
    int ids[] = {16, 0, 6, 6, 1}, rows = 5, width = 9;
    for (size_t i = 0; i < sizeof(w) / sizeof(w[0]); ++i)
        w[i] = (float)i / 16;
    buffer a = upload(w, sizeof(w)), b = upload(ids, sizeof(ids)), c = upload(NULL, sizeof(out));
    void *args[] = {&a.ptr, &b.ptr, &c.ptr, &rows, &width};
    CHECK(torch_backend_launch("resident_gather", 1, 128, args, NULL) == 0);
    readback(out, c, sizeof(out));
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < width; ++j)
            near(out[i * width + j], w[ids[i] * width + j], 0);
    release(c); release(b); release(a);
}

static void linear(int rows, int bias)
{
    enum { INPUTS = 67, OUTPUTS = 69, MAX_ROWS = 19 };
    float x[MAX_ROWS * INPUTS], w[OUTPUTS * INPUTS], b[OUTPUTS], out[MAX_ROWS * OUTPUTS];
    int inputs = INPUTS, outputs = OUTPUTS;
    for (int i = 0; i < rows * inputs; ++i)
        x[i] = (float)(i % 37 - 18) / 19;
    for (int i = 0; i < outputs * inputs; ++i)
        w[i] = (float)(i % 29 - 14) / 17;
    for (int i = 0; i < outputs; ++i)
        b[i] = (float)i / 32;
    buffer dx = upload(x, (size_t)rows * inputs * sizeof(float)), dw = upload(w, sizeof(w));
    buffer db = bias ? upload(b, sizeof(b)) : (buffer){0};
    buffer dout = upload(NULL, (size_t)rows * outputs * sizeof(float));
    void *args[] = {&dx.ptr, &dw.ptr, &db.ptr, &dout.ptr, &rows, &outputs, &inputs};
    int grids = rows <= 4 ? (rows * outputs + 7) / 8 : ((rows + 15) / 16) * ((outputs + 63) / 64);
    CHECK(torch_backend_launch("resident_linear", grids, 256, args, NULL) == 0);
    readback(out, dout, (size_t)rows * outputs * sizeof(float));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < outputs; ++j) {
            double want = bias ? b[j] : 0;
            for (int k = 0; k < inputs; ++k)
                want += (double)x[i * inputs + k] * w[j * inputs + k];
            near(out[i * outputs + j], want, 2e-5);
        }
    }
    release(dout); if (bias) release(db); release(dw); release(dx);
}

static void rms(void)
{
    enum { ROWS = 3, WIDTH = 153 };
    float x[ROWS * WIDTH], weight[WIDTH], out[ROWS * WIDTH], eps = 1e-6f;
    int width = WIDTH;
    for (int i = 0; i < ROWS * WIDTH; ++i)
        x[i] = (float)(i % 37 - 18) / 16;
    for (int i = 0; i < WIDTH; ++i)
        weight[i] = (float)(i % 13 + 1) / 11;
    buffer a = upload(x, sizeof(x)), b = upload(weight, sizeof(weight)), y = upload(NULL, sizeof(out));
    void *args[] = {&a.ptr, &b.ptr, &y.ptr, &width, &eps};
    CHECK(torch_backend_launch("resident_rms", ROWS, 128, args, NULL) == 0);
    readback(out, y, sizeof(out));
    for (int i = 0; i < ROWS; ++i) {
        double sum = 0;
        for (int j = 0; j < WIDTH; ++j)
            sum += (double)x[i * WIDTH + j] * x[i * WIDTH + j];
        for (int j = 0; j < WIDTH; ++j)
            near(out[i * WIDTH + j], x[i * WIDTH + j] * weight[j] / sqrt(sum / WIDTH + eps), 1e-6);
    }
    release(y); release(b); release(a);
}

static void rope(int interleaved)
{
    enum { ROWS = 3, HEADS = 2, WIDTH = 8, ANGLES = 11 * WIDTH / 2 };
    float x[ROWS * HEADS * WIDTH], out[ROWS * HEADS * WIDTH], s[ANGLES], c[ANGLES];
    int rows = ROWS, heads = HEADS, width = WIDTH, pos[ROWS] = {9, 10, 0};
    for (int i = 0; i < ROWS * HEADS * WIDTH; ++i)
        x[i] = (float)(i - 11) / 32;
    for (int i = 0; i < ANGLES; ++i) {
        s[i] = sinf((float)i / 7);
        c[i] = cosf((float)i / 7);
    }
    buffer dx = upload(x, sizeof(x)), dc = upload(c, sizeof(c)), ds = upload(s, sizeof(s));
    buffer dp = upload(pos, sizeof(pos));
    void *args[] = {&dx.ptr, &dc.ptr, &ds.ptr, &dp.ptr, &rows, &heads, &width, &interleaved};
    CHECK(torch_backend_launch("resident_rope", 1, 128, args, NULL) == 0);
    readback(out, dx, sizeof(out));
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < heads; ++h) {
            int base = (r * heads + h) * width;
            for (int i = 0; i < width / 2; ++i) {
                int a = base + (interleaved ? 2 * i : i);
                int b = a + (interleaved ? 1 : width / 2);
                int angle = pos[r] * width / 2 + i;
                near(out[a], (double)x[a] * c[angle] - (double)x[b] * s[angle], 1e-7);
                near(out[b], (double)x[b] * c[angle] + (double)x[a] * s[angle], 1e-7);
            }
        }
    }
    release(dp); release(ds); release(dc); release(dx);
}

static void paged_attention(void)
{
    enum { ROWS = 4, QH = 4, KH = 2, WIDTH = 9, PAGE = 16, PAGES = 128,
           KVTOK = 2 * PAGE * PAGES, KVWIDTH = KH * WIDTH, KV_ELEMENTS = KVTOK * KVWIDTH };
    float *k = malloc(KV_ELEMENTS * sizeof(*k)), *v = malloc(KV_ELEMENTS * sizeof(*v));
    CHECK(k && v);
    for (int i = 0; i < KV_ELEMENTS; ++i) {
        k[i] = (float)(i % 43 - 21) / 22;
        v[i] = (float)(i % 41 - 20) / 19;
    }
    int pages[PAGES * 2];
    for (int i = 0; i < PAGES * 2; ++i)
        pages[i] = PAGES * 2 - i - 1;
    int positions[ROWS] = {0, 15, 16, 2047}, requests[ROWS] = {0, 1, 0, 1}, slots[ROWS];
    float q[ROWS * QH * WIDTH], out[ROWS * QH * WIDTH], kn[ROWS * KVWIDTH], vn[ROWS * KVWIDTH];
    for (int i = 0; i < ROWS * QH * WIDTH; ++i)
        q[i] = (float)(i % 19 - 9) / 8;
    for (int i = 0; i < ROWS * KVWIDTH; ++i) {
        kn[i] = (float)(i % 13 - 6) / 5;
        vn[i] = (float)(i % 17 - 8) / 6;
    }
    for (int i = 0; i < ROWS; ++i)
        slots[i] = pages[requests[i] * PAGES + positions[i] / PAGE] * PAGE + positions[i] % PAGE;

    buffer keys = upload(k, KV_ELEMENTS * sizeof(*k)), vals = upload(v, KV_ELEMENTS * sizeof(*v));
    buffer nk = upload(kn, sizeof(kn)), nv = upload(vn, sizeof(vn)), slot = upload(slots, sizeof(slots));
    int rows = ROWS, stride = KVWIDTH;
    void *append[] = {&keys.ptr, &vals.ptr, &nk.ptr, &nv.ptr, &slot.ptr, &rows, &stride};
    CHECK(torch_backend_launch("resident_append", 1, 128, append, NULL) == 0);
    for (int i = 0; i < ROWS; ++i) {
        memcpy(k + slots[i] * stride, kn + i * stride, (size_t)stride * sizeof(float));
        memcpy(v + slots[i] * stride, vn + i * stride, (size_t)stride * sizeof(float));
    }
    buffer query = upload(q, sizeof(q)), pos = upload(positions, sizeof(positions));
    buffer req = upload(requests, sizeof(requests)), table = upload(pages, sizeof(pages));
    buffer output = upload(NULL, sizeof(out));
    int heads = QH, kh = KH, width = WIDTH, page = PAGE, max_pages = PAGES;
    float scale = 1.0f / sqrtf(width);
    void *args[] = {&query.ptr, &keys.ptr, &vals.ptr, &pos.ptr, &req.ptr, &table.ptr, &output.ptr,
                    &heads, &kh, &width, &page, &max_pages, &scale};
    CHECK(torch_backend_launch("resident_attention", rows * heads, 128, args, NULL) == 0);
    readback(out, output, sizeof(out));
    for (int r = 0; r < ROWS; ++r) {
        for (int h = 0; h < QH; ++h) {
            double z = 0, y[WIDTH] = {0};
            for (int p = 0; p <= positions[r]; ++p) {
                int block = pages[requests[r] * PAGES + p / PAGE];
                int offset = ((block * PAGE + p % PAGE) * KH + h / (QH / KH)) * WIDTH;
                const float *qr = q + (r * QH + h) * WIDTH;
                double dot = 0;
                for (int j = 0; j < WIDTH; ++j)
                    dot += (double)qr[j] * k[offset + j];
                double prob = exp(dot * scale);
                z += prob;
                for (int j = 0; j < WIDTH; ++j)
                    y[j] += prob * v[offset + j];
            }
            for (int j = 0; j < WIDTH; ++j)
                near(out[(r * QH + h) * WIDTH + j], y[j] / z, 2e-6);
        }
    }
    release(output); release(table); release(req); release(pos); release(query);
    release(slot); release(nv); release(nk); release(vals); release(keys);
    free(v); free(k);
}

static void activation_and_greedy(void)
{
    float g[] = {-12.0f, -1.5f, 0.0f, 1.5f, 12.0f}, up[] = {1.0f, -2.0f, 3.0f, 4.0f, -0.5f};
    float result[5];
    int n = 5;
    buffer a = upload(g, sizeof(g)), b = upload(up, sizeof(up));
    void *activation[] = {&a.ptr, &b.ptr, &n};
    CHECK(torch_backend_launch("resident_swiglu", 1, 128, activation, NULL) == 0);
    readback(result, a, sizeof(result));
    for (int i = 0; i < n; ++i)
        near(result[i], g[i] * up[i] / (1.0 + exp(-(double)g[i])), 1e-6);
    release(b); release(a);

    float logits[2 * 257];
    for (int i = 0; i < 2 * 257; ++i)
        logits[i] = -50.0f;
    logits[4] = logits[129] = 9.0f;
    logits[257 + 256] = 1.0f;
    int width = 257, greedy[2];
    buffer scores = upload(logits, sizeof(logits)), tokens = upload(NULL, sizeof(greedy));
    void *sample[] = {&scores.ptr, &tokens.ptr, &width};
    CHECK(torch_backend_launch("resident_greedy", 2, 128, sample, NULL) == 0);
    readback(greedy, tokens, sizeof(greedy));
    CHECK(greedy[0] == 4 && greedy[1] == 256);
    release(tokens); release(scores);
}

int main(int argc, char **argv)
{
#if defined(__ewokos__)
    const char *expected_backend = "sim";
    (void)argc;
    (void)argv;
#else
    CHECK(argc == 2);
    const char *expected_backend = argv[1];
#endif
    const torch_device_info *info = torch_backend_info();
    CHECK(info && !strcmp(info->backend, expected_backend));
    torch_arena_startup startup;
    CHECK(torch_arena_open(2 * 1024 * 1024, &arena, &startup) == 0);
    gather();
    linear(4, 1);
    linear(19, 0);
    rms();
    rope(0);
    rope(1);
    paged_attention();
    activation_and_greedy();
    CHECK(torch_arena_close(arena) == 0);
    printf("%s: %zu independently checked FP32 outputs and greedy tie-breaking passed\n",
           info->backend, matches);
    CHECK(torch_backend_close() == 0);
    return 0;
}
