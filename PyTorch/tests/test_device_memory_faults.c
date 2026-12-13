/* Isolate each open/allocate failure using the same arena implementation. */
#include "device_backend.h"
#include "device_memory.h"
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned host_calls, host_live, device_calls, device_live;
static unsigned fail_host_call, fail_device_call;
static int fail_probe;

void *__real_malloc(size_t bytes);
void *__real_calloc(size_t count, size_t bytes);
void __real_free(void *ptr);

void *__wrap_malloc(size_t bytes)
{
    if (++host_calls == fail_host_call)
        return NULL;
    void *ptr = __real_malloc(bytes);
    host_live += ptr != NULL;
    return ptr;
}

void *__wrap_calloc(size_t count, size_t bytes)
{
    if (++host_calls == fail_host_call)
        return NULL;
    void *ptr = __real_calloc(count, bytes);
    host_live += ptr != NULL;
    return ptr;
}

void __wrap_free(void *ptr)
{
    host_live -= ptr != NULL;
    __real_free(ptr);
}

void torch_set_error(const char *fmt, ...)
{
    (void)fmt;
}

int torch_kuda_ready(void)
{
    return 0;
}

int device_check_owner(void)
{
    return 0;
}

int device_alloc(size_t size, torch_dptr *out)
{
    (void)size;
    *out = 0;
    if (++device_calls == fail_device_call)
        return -1;
    assert(!device_live);
    device_live++;
    *out = 256;
    return 0;
}

int device_free(torch_dptr ptr)
{
    assert(ptr == 256 && device_live == 1);
    --device_live;
    return 0;
}

int device_mem_info(size_t *available, size_t *total)
{
    assert(!device_live);
    *available = *total = 2 * TORCH_ARENA_HEADROOM;
    return 0;
}

int torch_backend_launch(const char *name, int grid, int block,
                         void **params, float *elapsed_ms)
{
    (void)name;
    (void)grid;
    (void)block;
    (void)params;
    (void)elapsed_ms;
    return fail_probe ? -1 : 0;
}

int device_h2d(torch_dptr dst, const void *src, size_t bytes)
{
    (void)src;
    assert(dst == 256 && bytes == 12 && device_live == 1);
    return 0;
}

int device_d2h(void *dst, torch_dptr src, size_t bytes)
{
    assert(src == 264 && bytes == 4 && device_live == 1);
    *(float *)dst = 3.0f;
    return 0;
}

int device_d2d(torch_dptr dst, torch_dptr src, size_t bytes)
{
    (void)dst;
    (void)src;
    (void)bytes;
    return -1;
}

int device_zero(torch_dptr dst, size_t bytes)
{
    (void)dst;
    (void)bytes;
    return -1;
}

static void failed_open(unsigned host, unsigned device, int probe)
{
    host_calls = device_calls = 0;
    fail_host_call = host;
    fail_device_call = device;
    fail_probe = probe;
    torch_arena *arena;
    torch_arena_startup startup;
    assert(torch_arena_open(1024, &arena, &startup) == -1);
    assert(!arena && !torch_arena_current() && !host_live && !device_live);
}

int main(void)
{
    failed_open(0, 1, 0); /* Probe allocation */
    failed_open(0, 0, 1); /* Probe execution */
    failed_open(1, 0, 0); /* Arena metadata */
    failed_open(2, 0, 0); /* Initial span metadata */
    failed_open(0, 2, 0); /* Arena device reservation */

    host_calls = device_calls = 0;
    fail_host_call = 3; /* Split metadata */
    fail_device_call = 0;
    torch_arena *arena;
    torch_arena_startup startup;
    assert(torch_arena_open(1024, &arena, &startup) == 0);
    torch_allocation alloc;
    assert(torch_arena_alloc(arena, 64, TORCH_MEM_METADATA, &alloc) == -1 && !alloc);
    torch_arena_stats stats;
    assert(torch_arena_snapshot(arena, &stats) == 0);
    assert(stats.free_bytes == 1024 && stats.largest_free_span_bytes == 1024 &&
           !stats.live_payload_bytes && !stats.live_aligned_bytes &&
           !stats.suballocation_count && !stats.peak_live_bytes &&
           stats.rejected_allocation_count == 1 && stats.device_allocation_count == 1);
    assert(torch_arena_alloc(arena, 64, TORCH_MEM_METADATA, &alloc) == 0);
    assert(torch_arena_free(arena, alloc) == 0);
    assert(torch_arena_close(arena) == 0);
    assert(!torch_arena_current() && !host_live && !device_live);
    puts("Injected probe/allocation failures rolled back all owned state.");
    return 0;
}
