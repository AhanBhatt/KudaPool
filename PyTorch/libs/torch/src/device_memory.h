/* Bounded device allocations for a single engine on its backend owner thread. */
#ifndef TORCH_DEVICE_MEMORY_H
#define TORCH_DEVICE_MEMORY_H

#include "torch.h"

#define TORCH_ARENA_ALIGNMENT 256u
#define TORCH_ARENA_HEADROOM ((size_t)512 * 1024 * 1024)
#define TORCH_ARENA_DEFAULT ((uint64_t)4096 * 1024 * 1024)

typedef struct torch_arena torch_arena;
typedef uint64_t torch_allocation;

typedef enum {
    TORCH_MEM_WEIGHTS, TORCH_MEM_KV, TORCH_MEM_WORKSPACE, TORCH_MEM_METADATA,
    TORCH_MEM_ALIGNMENT, TORCH_MEM_CATEGORY_COUNT
} torch_mem_category;

typedef enum {
    TORCH_COPY_H2D, TORCH_COPY_D2H, TORCH_COPY_D2D, TORCH_COPY_KIND_COUNT
} torch_copy_kind;

typedef struct {
    size_t arena_reserved_bytes, live_payload_bytes, live_aligned_bytes;
    size_t free_bytes, largest_free_span_bytes, peak_live_bytes;
    size_t bytes_by_category[TORCH_MEM_CATEGORY_COUNT];
    size_t logical_kv_used_bytes, kv_reserved_bytes, suballocation_count;
    size_t device_allocation_count; /* Current driver allocations owned by the arena. */
    uint64_t rejected_allocation_count, cpu_fallback_count;
    uint64_t copy_bytes[TORCH_COPY_KIND_COUNT][TORCH_MEM_CATEGORY_COUNT];
    uint64_t copy_calls[TORCH_COPY_KIND_COUNT][TORCH_MEM_CATEGORY_COUNT];
} torch_arena_stats;

/* Whole-device observations are deliberately outside torch_arena_stats. */
typedef struct {
    size_t free_before_reserve, total_bytes;
    size_t released_probe_bytes;
} torch_arena_startup;

torch_arena *torch_arena_current(void);
int torch_arena_open(size_t bytes, torch_arena **out, torch_arena_startup *startup);
int torch_arena_close(torch_arena *arena);
int torch_arena_alloc(torch_arena *arena, size_t bytes, torch_mem_category category,
                      torch_allocation *out);
int torch_arena_free(torch_arena *arena, torch_allocation id);
int torch_arena_snapshot(torch_arena *arena, torch_arena_stats *out);
int torch_arena_offset(torch_arena *arena, torch_allocation id,
                       size_t *offset, size_t *payload, size_t *aligned, int *category);
int torch_arena_set_kv_used(torch_arena *arena, size_t bytes);
/* Validated pointer for synchronous kernel arguments. Only payload is usable. */
int torch_arena_pointer(torch_arena *arena, torch_allocation id, size_t offset,
                        size_t bytes, torch_dptr *out);
int torch_arena_h2d(torch_arena *arena, torch_allocation dst, size_t offset,
                    const void *src, size_t bytes);
int torch_arena_d2h(torch_arena *arena, void *dst, torch_allocation src,
                    size_t offset, size_t bytes);
/* Non-overlapping ranges. Count D2D traffic under the destination category. */
int torch_arena_d2d(torch_arena *arena, torch_allocation dst, size_t dst_offset,
                    torch_allocation src, size_t src_offset, size_t bytes);
int torch_arena_zero(torch_arena *arena, torch_allocation dst, size_t offset,
                     size_t bytes);

#endif
