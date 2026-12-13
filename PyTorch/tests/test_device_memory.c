/* Runs against the SIM and CUDA host builds with the same assertions. */
#include "device_backend.h"
#include "device_memory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIB ((size_t)1024 * 1024)

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s failed (%s)\n", __FILE__, __LINE__, #expr, torch_last_error()); \
        exit(1); \
    } \
} while (0)

static torch_arena_stats snapshot(torch_arena *arena)
{
    torch_arena_stats s;
    CHECK(torch_arena_snapshot(arena, &s) == 0);
    CHECK(s.live_aligned_bytes + s.free_bytes == s.arena_reserved_bytes);
    CHECK(s.live_payload_bytes + s.bytes_by_category[TORCH_MEM_ALIGNMENT] ==
          s.live_aligned_bytes);
    size_t sum = 0;
    for (unsigned i = 0; i < TORCH_MEM_CATEGORY_COUNT; ++i)
        sum += s.bytes_by_category[i];
    CHECK(sum == s.live_aligned_bytes);
    CHECK(s.largest_free_span_bytes <= s.free_bytes);
    CHECK(s.logical_kv_used_bytes <= s.kv_reserved_bytes);
    CHECK(s.kv_reserved_bytes == s.bytes_by_category[TORCH_MEM_KV]);
    CHECK(s.device_allocation_count == 1);
    return s;
}

static void test_reservation(void)
{
    torch_arena *arena = NULL;
    torch_arena_startup startup;
    size_t before, after, total;
    CHECK(device_mem_info(&before, &total) == 0);
    CHECK(torch_arena_open(1, &arena, &startup) == -1 && !arena);
    const size_t impossible = total - total % TORCH_ARENA_ALIGNMENT;
    CHECK(torch_arena_open(impossible, &arena, &startup) == -1 && !arena);
    CHECK(strstr(torch_last_error(), "headroom") != NULL);
    CHECK(startup.released_probe_bytes == 12);
    CHECK(!torch_arena_current());
    CHECK(torch_arena_open(TORCH_ARENA_DEFAULT, &arena, &startup) == 0);
    CHECK(torch_arena_current() == arena);
    CHECK(startup.released_probe_bytes == 12 &&
          startup.free_before_reserve >= TORCH_ARENA_DEFAULT + TORCH_ARENA_HEADROOM);
    const torch_arena_stats s = snapshot(arena);
    CHECK(s.arena_reserved_bytes == TORCH_ARENA_DEFAULT && !s.live_aligned_bytes &&
          s.largest_free_span_bytes == TORCH_ARENA_DEFAULT);
    CHECK(device_mem_info(&after, &total) == 0);
    printf("{\"arena_reserved_bytes\":%llu,\"live_aligned_bytes\":%llu,"
           "\"free_bytes\":%llu,\"driver_allocations\":%zu,"
           "\"device_free_before_bytes\":%llu,\"device_free_after_bytes\":%llu,"
           "\"device_total_bytes\":%llu,\"released_probe_bytes\":%zu}\n",
           (unsigned long long)s.arena_reserved_bytes,
           (unsigned long long)s.live_aligned_bytes, (unsigned long long)s.free_bytes,
           s.device_allocation_count, (unsigned long long)startup.free_before_reserve,
           (unsigned long long)after, (unsigned long long)total, startup.released_probe_bytes);
    CHECK(torch_arena_close(arena) == 0);
    CHECK(!torch_arena_current());
    CHECK(device_mem_info(&after, &total) == 0);
    printf("{\"device_free_after_arena_close_bytes\":%llu}\n", (unsigned long long)after);
    /* Display or driver activity may change the native device-wide snapshot. */
    if (!strcmp(torch_backend_info()->backend, "sim"))
        CHECK(before == after);
}

static void test_suballocation(void)
{
    torch_arena *arena, *duplicate;
    torch_arena_startup startup;
    torch_allocation weights, scratch, kv, metadata, rejected;
    torch_dptr base, ptr;
    CHECK(torch_arena_open(1024, &arena, &startup) == 0);
    CHECK(torch_arena_open(1024, &duplicate, &startup) == -1 && !duplicate);
    CHECK(torch_backend_close() == -1);
    CHECK(torch_kuda_alloc(12, &ptr) == -1 && !ptr);
    CHECK(torch_kuda_upload("a", 1, &ptr) == -1 && !ptr);
    CHECK(torch_arena_alloc(arena, 257, TORCH_MEM_WEIGHTS, &weights) == 0);
    CHECK(torch_arena_alloc(arena, 17, TORCH_MEM_WORKSPACE, &scratch) == 0);
    CHECK(torch_arena_alloc(arena, 248, TORCH_MEM_KV, &kv) == 0);
    CHECK(torch_arena_pointer(arena, weights, 0, 257, &base) == 0 && base % 256 == 0);
    CHECK(torch_arena_pointer(arena, scratch, 0, 17, &ptr) == 0 && ptr == base + 512);
    CHECK(torch_arena_pointer(arena, kv, 0, 248, &ptr) == 0 && ptr == base + 768);
    torch_arena_stats s = snapshot(arena);
    CHECK(s.live_payload_bytes == 522 && s.live_aligned_bytes == 1024 &&
          s.suballocation_count == 3 && s.peak_live_bytes == 1024 && s.free_bytes == 0);
    CHECK(s.bytes_by_category[TORCH_MEM_WEIGHTS] == 257 &&
          s.bytes_by_category[TORCH_MEM_WORKSPACE] == 17 &&
          s.bytes_by_category[TORCH_MEM_ALIGNMENT] == 502);
    CHECK(torch_arena_close(arena) == -1);
    CHECK(torch_arena_set_kv_used(arena, 249) == -1);
    CHECK(torch_arena_set_kv_used(arena, 24) == 0);
    CHECK(torch_arena_free(arena, kv) == -1);

    unsigned char input[] = {1, 2, 3, 4}, result[sizeof(input)];
    CHECK(torch_arena_h2d(arena, weights, 253, input, sizeof(input)) == 0);
    CHECK(torch_arena_d2d(arena, kv, 244, weights, 253, sizeof(input)) == 0);
    CHECK(torch_arena_d2h(arena, result, kv, 244, sizeof(result)) == 0);
    CHECK(!memcmp(input, result, sizeof(result)));
    CHECK(torch_arena_d2d(arena, kv, 243, kv, 244, sizeof(input)) == -1);
    CHECK(torch_arena_h2d(arena, kv, 245, input, sizeof(input)) == -1);
    CHECK(torch_arena_zero(arena, kv, 244, sizeof(input)) == 0);
    CHECK(torch_arena_d2h(arena, result, kv, 244, sizeof(result)) == 0);
    CHECK(!memcmp(result, (unsigned char[sizeof(result)]){0}, sizeof(result)));
    s = snapshot(arena);
    CHECK(s.copy_bytes[TORCH_COPY_H2D][TORCH_MEM_WEIGHTS] == 4 &&
          s.copy_bytes[TORCH_COPY_D2D][TORCH_MEM_KV] == 4 &&
          s.copy_bytes[TORCH_COPY_D2H][TORCH_MEM_KV] == 8 &&
          s.copy_calls[TORCH_COPY_H2D][TORCH_MEM_WEIGHTS] == 1 &&
          s.copy_calls[TORCH_COPY_D2D][TORCH_MEM_KV] == 1 &&
          s.copy_calls[TORCH_COPY_D2H][TORCH_MEM_KV] == 2);

    CHECK(torch_arena_free(arena, weights) == 0);
    CHECK(torch_arena_free(arena, weights) == -1);
    CHECK(torch_arena_set_kv_used(arena, 0) == 0);
    CHECK(torch_arena_free(arena, kv) == 0);
    s = snapshot(arena);
    CHECK(s.free_bytes == 768 && s.largest_free_span_bytes == 512);
    CHECK(torch_arena_alloc(arena, 513, TORCH_MEM_METADATA, &rejected) == -1 && !rejected);
    CHECK(torch_arena_alloc(arena, SIZE_MAX, TORCH_MEM_METADATA, &rejected) == -1 && !rejected);
    CHECK(torch_arena_alloc(arena, 1, TORCH_MEM_ALIGNMENT, &rejected) == -1 && !rejected);
    s = snapshot(arena);
    CHECK(s.rejected_allocation_count == 3 && s.live_payload_bytes == 17 &&
          s.free_bytes == 768 && s.suballocation_count == 1);
    CHECK(torch_arena_alloc(arena, 64, TORCH_MEM_METADATA, &metadata) == 0);
    CHECK(torch_arena_pointer(arena, metadata, 0, 64, &ptr) == 0 && ptr == base);
    CHECK(torch_arena_pointer(arena, weights, 0, 1, &ptr) == -1);
    CHECK(torch_arena_free(arena, scratch) == 0);
    CHECK(torch_arena_free(arena, metadata) == 0);
    s = snapshot(arena);
    CHECK(!s.live_payload_bytes && !s.suballocation_count &&
          s.largest_free_span_bytes == 1024 && s.peak_live_bytes == 1024);
    CHECK(torch_arena_alloc(arena, 1024, TORCH_MEM_WORKSPACE, &scratch) == 0);
    CHECK(torch_arena_free(arena, scratch) == 0);
    CHECK(torch_arena_close(arena) == 0);
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    const torch_device_info *info = torch_backend_info();
    CHECK(info && !strcmp(info->backend, argv[1]));
    printf("backend=%s device=%s\n", info->backend, info->name);
    test_reservation();
    test_suballocation();
    CHECK(torch_backend_close() == 0);
    puts("Arena reservation, reconciliation, copy, fragmentation, rollback and release passed.");
    return 0;
}
