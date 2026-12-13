/* CPU, KUDA SIM and native CUDA share the same tensor ABI and checks. */
#include "device_backend.h"
#include "torch_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s failed (%s)\n", __FILE__, __LINE__, #expr, torch_last_error()); \
        exit(1); \
    } \
} while (0)

static torch_arena_stats snapshot(torch_arena *arena)
{
    torch_arena_stats stats;
    CHECK(torch_arena_snapshot(arena, &stats) == 0);
    return stats;
}

static void test_aliases(torch_arena *arena)
{
    const float values[] = {1, 2, 3, 4, 5, 6};
    torch_tensor *base = torch_tensor_new(TORCH_F32, TORCH_CPU, 2, (int64_t[]){2, 3});
    CHECK(base);
    memcpy(torch_tensor_host_write(base), values, sizeof(values));
    torch_tensor *column = torch_select(base, 1, 1);
    CHECK(column);
    torch_tensor *gpu = torch_tensor_to(base, TORCH_KUDA);
    CHECK(gpu && gpu->storage == base->storage && gpu->storage->device_ordinal == 0);
    torch_tensor *view = torch_select(gpu, 1, 1);
    torch_tensor *row = torch_select(gpu, 0, 1);
    CHECK(view && row && column->storage->refcount == 5);
    torch_tensor_release(base);
    torch_tensor_release(gpu);
    CHECK(column->storage->refcount == 3);

    torch_dptr ptr;
    CHECK(torch_tensor_device_read(view, TORCH_MEM_WORKSPACE, &ptr) == 0);
    CHECK(torch_tensor_device_read(view, TORCH_MEM_WORKSPACE, &ptr) == 0);
    torch_arena_stats stats = snapshot(arena);
    CHECK(stats.suballocation_count == 1 && stats.live_payload_bytes == sizeof(values));
    CHECK(stats.copy_calls[TORCH_COPY_H2D][TORCH_MEM_WORKSPACE] == 1);
    uint64_t version = row->storage->version;
    CHECK(torch_tensor_device_write(row, TORCH_MEM_WORKSPACE, 0, &ptr) == 0);
    CHECK(torch_tensor_host_read(column) == NULL);
    CHECK(device_zero(ptr, sizeof(float)) == 0);
    CHECK(torch_tensor_device_commit(row) == 0);
    CHECK(column->storage->version == version + 1);
    CHECK(torch_tensor_get(row, 0) == 0.0 && torch_tensor_get(row, 1) == 5.0);
    CHECK(torch_tensor_get(column, 0) == 2.0 && torch_tensor_get(column, 1) == 5.0);
    CHECK(snapshot(arena).copy_calls[TORCH_COPY_D2H][TORCH_MEM_WORKSPACE] == 1);

    /* A host write through the strided alias preserves the other elements. */
    CHECK(torch_fill_(column, 9) == 0);
    CHECK(torch_tensor_get(row, 0) == 0.0 && torch_tensor_get(row, 1) == 9.0);
    CHECK(torch_tensor_device_read(view, TORCH_MEM_WORKSPACE, &ptr) == 0);
    CHECK(torch_tensor_device_read(view, TORCH_MEM_WORKSPACE, &ptr) == 0);
    CHECK(snapshot(arena).copy_calls[TORCH_COPY_H2D][TORCH_MEM_WORKSPACE] == 2);
    CHECK(torch_fill_(column, 8) == 0);
    CHECK(torch_tensor_device_read(view, TORCH_MEM_WORKSPACE, &ptr) == 0);
    CHECK(snapshot(arena).copy_calls[TORCH_COPY_H2D][TORCH_MEM_WORKSPACE] == 3);

    torch_tensor *clone = torch_tensor_clone(view);
    CHECK(clone && clone->storage != view->storage && torch_tensor_is_contiguous(clone));
    CHECK(!clone->storage->data);
    stats = snapshot(arena);
    CHECK(stats.suballocation_count == 2 && stats.copy_bytes[TORCH_COPY_D2D][TORCH_MEM_WORKSPACE] == 8);
    CHECK(stats.copy_calls[TORCH_COPY_H2D][TORCH_MEM_WORKSPACE] == 3 &&
          stats.copy_calls[TORCH_COPY_D2H][TORCH_MEM_WORKSPACE] == 1);
    CHECK(torch_tensor_get(clone, 0) == 8.0 && torch_tensor_get(clone, 1) == 8.0);
    CHECK(snapshot(arena).copy_calls[TORCH_COPY_D2H][TORCH_MEM_WORKSPACE] == 2);
    CHECK(torch_copy_(row, row) == 0);
    CHECK(torch_add(row, row) == NULL && strstr(torch_last_error(), "arena mode"));
    torch_tensor_release(clone);
    torch_tensor_release(column);
    torch_tensor_release(row);
    CHECK(snapshot(arena).suballocation_count == 1);
    torch_tensor_release(view);
    CHECK(snapshot(arena).suballocation_count == 0);
}

static void test_overlap(torch_device device)
{
    torch_tensor *x = torch_tensor_new(TORCH_I64, device, 1, (int64_t[]){4});
    CHECK(x);
    const int64_t ints[] = {INT64_MIN, INT64_MAX, 9007199254740993LL, 2};
    memcpy(torch_tensor_host_write(x), ints, sizeof(ints));
    if (device == TORCH_KUDA) {
        torch_dptr p;
        CHECK(torch_tensor_device_read(x, TORCH_MEM_WORKSPACE, &p) == 0);
    }
    torch_tensor *first = torch_slice(x, 0, 0, 3, 1);
    torch_tensor *second = torch_slice(x, 0, 1, 4, 1);
    CHECK(first && second && torch_copy_(second, first) == -1);
    CHECK(!memcmp(torch_tensor_host_read(x), ints, sizeof(ints)));
    torch_tensor *copy = torch_tensor_clone(second);
    CHECK(copy && !memcmp(torch_tensor_host_read(copy), ints + 1, 3 * sizeof(int64_t)));
    torch_tensor_release(copy);
    torch_tensor_release(first);
    torch_tensor_release(second);
    torch_tensor_release(x);
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    const torch_device_info *info = torch_backend_info();
    CHECK(info && !strcmp(info->backend, argv[1]));
    test_overlap(TORCH_CPU);
    torch_arena *arena;
    torch_arena_startup startup;
    CHECK(torch_arena_open(2 * 1024 * 1024, &arena, &startup) == 0);
    test_aliases(arena);
    test_overlap(TORCH_KUDA);
    for (int i = 0; i < 10000; ++i) {
        torch_tensor *base = torch_tensor_new(TORCH_F32, TORCH_CPU, 1, (int64_t[]){4});
        CHECK(base);
        torch_tensor *gpu = torch_tensor_to(base, TORCH_KUDA);
        CHECK(gpu);
        torch_tensor *view = torch_slice(gpu, 0, 0, 4, 2);
        CHECK(view);
        torch_tensor_release(gpu);
        torch_tensor_release(base);
        CHECK(torch_fill_(view, i) == 0);
        torch_tensor_release(view);
    }
    torch_arena_stats stats = snapshot(arena);
    CHECK(!stats.suballocation_count && !stats.live_payload_bytes &&
          stats.free_bytes == stats.arena_reserved_bytes &&
          stats.largest_free_span_bytes == stats.arena_reserved_bytes);
    CHECK(torch_arena_close(arena) == 0);
    printf("%s: CPU and device aliases, exact copies and 10,000 allocate/view/write/free cycles passed\n",
           info->backend);
    CHECK(torch_backend_close() == 0);
    return 0;
}
