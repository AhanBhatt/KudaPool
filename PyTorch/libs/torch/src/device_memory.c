#include "device_memory.h"
#include "device_backend.h"
#include <stdlib.h>

typedef struct span {
    struct span *next;
    size_t offset, aligned, payload;
    torch_allocation id; /* 0 denotes a free span. */
    torch_mem_category category;
} span;

struct torch_arena {
    torch_dptr base;
    span *head;
    torch_arena_stats stats;
};

static torch_arena *current;
static torch_allocation last_id;

static int error(const char *message)
{
    torch_set_error("device arena: %s", message);
    return -1;
}

torch_arena *torch_arena_current(void)
{
    return current;
}

static int check(torch_arena *arena)
{
    if (!arena || arena != current)
        return error("arena is not open");
    return device_check_owner();
}

/* Touch the allocation, copy paths and a compiled kernel before measuring
 * headroom. This transient driver allocation is released on every exit. */
static int warmup(size_t *released)
{
    float data[] = {1.0f, 2.0f, 0.0f};
    torch_dptr probe = 0;
    if (device_alloc(sizeof(data), &probe))
        return -1;
    torch_dptr y = probe + sizeof(float), z = y + sizeof(float);
    int n = 1;
    void *params[] = {&probe, &y, &z, &n};
    int failed = device_h2d(probe, data, sizeof(data)) ||
                 torch_backend_launch("vec_add", 1, 32, params, NULL) ||
                 device_d2h(&data[2], z, sizeof(float));
    if (device_free(probe))
        return -1;
    *released = sizeof(data);
    if (failed)
        return -1;
    return data[2] == 3.0f ? 0 : error("warm-up result mismatch");
}

int torch_arena_open(size_t bytes, torch_arena **out, torch_arena_startup *startup)
{
    *out = NULL;
    *startup = (torch_arena_startup){0};
    if (current)
        return error("an arena is already open");
    if (!bytes || bytes % TORCH_ARENA_ALIGNMENT ||
        bytes > SIZE_MAX - TORCH_ARENA_HEADROOM)
        return error("reservation must be a nonzero multiple of 256 without size overflow");
    if (torch_kuda_ready() || warmup(&startup->released_probe_bytes) ||
        device_mem_info(&startup->free_before_reserve, &startup->total_bytes))
        return -1;
    if (startup->free_before_reserve < bytes + TORCH_ARENA_HEADROOM) {
        torch_set_error("device arena: requested %llu plus %llu headroom bytes, observed %llu free",
                        (unsigned long long)bytes,
                        (unsigned long long)TORCH_ARENA_HEADROOM,
                        (unsigned long long)startup->free_before_reserve);
        return -1;
    }

    torch_arena *arena = calloc(1, sizeof(*arena));
    if (!arena)
        return error("cannot allocate arena metadata");
    arena->head = calloc(1, sizeof(*arena->head));
    if (!arena->head) {
        free(arena);
        return error("cannot allocate initial span metadata");
    }
    if (device_alloc(bytes, &arena->base)) {
        free(arena->head);
        free(arena);
        return -1;
    }
    if (arena->base % TORCH_ARENA_ALIGNMENT) {
        int failed = device_free(arena->base);
        free(arena->head);
        free(arena);
        return failed ? -1 : error("device allocation is not 256-byte aligned");
    }
    arena->head->aligned = bytes;
    arena->stats = (torch_arena_stats){
        .arena_reserved_bytes = bytes, .free_bytes = bytes, .device_allocation_count = 1
    };
    *out = current = arena;
    return 0;
}

int torch_arena_close(torch_arena *arena)
{
    if (check(arena))
        return -1;
    if (arena->stats.suballocation_count)
        return error("cannot release arena with live allocations");
    if (device_free(arena->base))
        return -1;
    free(arena->head);
    free(arena);
    current = NULL;
    return 0;
}

static int reject(torch_arena *arena, const char *message)
{
    ++arena->stats.rejected_allocation_count;
    return error(message);
}

int torch_arena_alloc(torch_arena *arena, size_t bytes, torch_mem_category category,
                      torch_allocation *out)
{
    *out = 0;
    if (check(arena))
        return -1;
    if ((unsigned)category >= TORCH_MEM_ALIGNMENT || !bytes ||
        bytes > SIZE_MAX - (TORCH_ARENA_ALIGNMENT - 1) || last_id == UINT64_MAX)
        return reject(arena, "invalid suballocation size, category or ID");
    const size_t aligned = (bytes + TORCH_ARENA_ALIGNMENT - 1) &
                           ~(size_t)(TORCH_ARENA_ALIGNMENT - 1);
    span *s = arena->head;
    while (s && (s->id || s->aligned < aligned))
        s = s->next;
    if (!s)
        return reject(arena, "no contiguous span fits the requested suballocation");
    if (s->aligned > aligned) {
        span *rest = malloc(sizeof(*rest));
        if (!rest)
            return reject(arena, "cannot allocate span metadata");
        *rest = (span){.offset = s->offset + aligned, .aligned = s->aligned - aligned,
                       .next = s->next};
        s->next = rest;
    }
    s->id = ++last_id;
    s->payload = bytes;
    s->aligned = aligned;
    s->category = category;
    torch_arena_stats *stats = &arena->stats;
    stats->live_payload_bytes += bytes;
    stats->live_aligned_bytes += aligned;
    stats->free_bytes -= aligned;
    if (stats->peak_live_bytes < stats->live_aligned_bytes)
        stats->peak_live_bytes = stats->live_aligned_bytes;
    stats->bytes_by_category[category] += bytes;
    stats->bytes_by_category[TORCH_MEM_ALIGNMENT] += aligned - bytes;
    if (category == TORCH_MEM_KV)
        stats->kv_reserved_bytes += bytes;
    ++stats->suballocation_count;
    *out = s->id;
    return 0;
}

static void merge_next(span *s)
{
    span *next = s->next;
    if (next && !next->id) {
        s->aligned += next->aligned;
        s->next = next->next;
        free(next);
    }
}

int torch_arena_free(torch_arena *arena, torch_allocation id)
{
    if (check(arena))
        return -1;
    if (!id)
        return error("invalid allocation ID");
    span *s = arena->head, *prev = NULL;
    while (s && s->id != id) {
        prev = s;
        s = s->next;
    }
    if (!s)
        return error("allocation is not live");
    torch_arena_stats *stats = &arena->stats;
    if (s->category == TORCH_MEM_KV) {
        if (stats->kv_reserved_bytes - s->payload < stats->logical_kv_used_bytes)
            return error("clear logical KV usage before freeing its reserved storage");
        stats->kv_reserved_bytes -= s->payload;
    }
    stats->live_payload_bytes -= s->payload;
    stats->live_aligned_bytes -= s->aligned;
    stats->free_bytes += s->aligned;
    stats->bytes_by_category[s->category] -= s->payload;
    stats->bytes_by_category[TORCH_MEM_ALIGNMENT] -= s->aligned - s->payload;
    --stats->suballocation_count;
    s->id = s->payload = 0;
    merge_next(s);
    if (prev && !prev->id)
        merge_next(prev);
    return 0;
}

int torch_arena_snapshot(torch_arena *arena, torch_arena_stats *out)
{
    if (check(arena))
        return -1;
    *out = arena->stats;
    for (const span *s = arena->head; s; s = s->next)
        if (!s->id && s->aligned > out->largest_free_span_bytes)
            out->largest_free_span_bytes = s->aligned;
    return 0;
}

int torch_arena_set_kv_used(torch_arena *arena, size_t bytes)
{
    if (check(arena))
        return -1;
    if (bytes > arena->stats.kv_reserved_bytes)
        return error("logical KV usage exceeds reserved payload");
    arena->stats.logical_kv_used_bytes = bytes;
    return 0;
}

static const span *range(torch_arena *arena, torch_allocation id,
                         size_t offset, size_t bytes)
{
    if (id) {
        for (const span *s = arena->head; s; s = s->next) {
            if (s->id == id && offset <= s->payload && bytes <= s->payload - offset)
                return s;
        }
    }
    error("allocation is not live or range exceeds payload");
    return NULL;
}

int torch_arena_pointer(torch_arena *arena, torch_allocation id, size_t offset,
                        size_t bytes, torch_dptr *out)
{
    *out = 0;
    if (check(arena))
        return -1;
    const span *s = range(arena, id, offset, bytes);
    if (!s)
        return -1;
    *out = arena->base + s->offset + offset;
    return 0;
}

int torch_arena_offset(torch_arena *arena, torch_allocation id,
                       size_t *offset, size_t *payload, size_t *aligned, int *category)
{
    if (check(arena))
        return -1;
    const span *s = range(arena, id, 0, 0);
    if (!s)
        return -1;
    *offset = s->offset;
    *payload = s->payload;
    *aligned = s->aligned;
    *category = (int)s->category;
    return 0;
}

static void count_copy(torch_arena *arena, torch_copy_kind kind,
                       torch_mem_category category, size_t bytes)
{
    if (bytes) {
        arena->stats.copy_bytes[kind][category] += bytes;
        ++arena->stats.copy_calls[kind][category];
    }
}

int torch_arena_h2d(torch_arena *arena, torch_allocation dst, size_t offset,
                    const void *src, size_t bytes)
{
    if (check(arena))
        return -1;
    const span *s = range(arena, dst, offset, bytes);
    if (!s || device_h2d(arena->base + s->offset + offset, src, bytes))
        return -1;
    count_copy(arena, TORCH_COPY_H2D, s->category, bytes);
    return 0;
}

int torch_arena_d2h(torch_arena *arena, void *dst, torch_allocation src,
                    size_t offset, size_t bytes)
{
    if (check(arena))
        return -1;
    const span *s = range(arena, src, offset, bytes);
    if (!s || device_d2h(dst, arena->base + s->offset + offset, bytes))
        return -1;
    count_copy(arena, TORCH_COPY_D2H, s->category, bytes);
    return 0;
}

int torch_arena_d2d(torch_arena *arena, torch_allocation dst, size_t dst_offset,
                    torch_allocation src, size_t src_offset, size_t bytes)
{
    if (check(arena))
        return -1;
    const span *d = range(arena, dst, dst_offset, bytes);
    const span *s = range(arena, src, src_offset, bytes);
    if (!d || !s)
        return -1;
    if (d == s && bytes && dst_offset < src_offset + bytes && src_offset < dst_offset + bytes)
        return error("overlapping device copy");
    if (device_d2d(arena->base + d->offset + dst_offset,
                   arena->base + s->offset + src_offset, bytes))
        return -1;
    count_copy(arena, TORCH_COPY_D2D, d->category, bytes);
    return 0;
}

int torch_arena_zero(torch_arena *arena, torch_allocation dst, size_t offset,
                     size_t bytes)
{
    if (check(arena))
        return -1;
    const span *s = range(arena, dst, offset, bytes);
    return s ? device_zero(arena->base + s->offset + offset, bytes) : -1;
}
