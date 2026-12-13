#include "torch_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

const void *torch_storage_host_read(torch_storage *s)
{
    if (s->validity & TORCH_DEVICE_WRITE) {
        torch_set_error("cannot read storage while a device write is pending");
        return NULL;
    }
    if (s->validity & TORCH_HOST_VALID)
        return s->data;
    if (!(s->validity & TORCH_DEVICE_VALID)) {
        torch_set_error("storage has no valid copy");
        return NULL;
    }
    void *host = s->data;
    if (!host || s->immutable_host) {
        host = malloc(s->nbytes ? s->nbytes : 1);
        if (!host) {
            torch_set_error("could not allocate host tensor storage");
            return NULL;
        }
    }
    if (torch_arena_d2h(s->arena, host, s->allocation_id, 0, s->nbytes)) {
        if (host != s->data)
            free(host);
        return NULL;
    }
    if (s->immutable_host) {
        if (s->release)
            s->release(s->owner);
        s->owner = NULL;
        s->release = NULL;
        s->immutable_host = 0;
    }
    s->data = host;
    s->validity |= TORCH_HOST_VALID;
    return host;
}

static size_t tensor_offset_bytes(const torch_tensor *t)
{
    return (size_t)t->offset * torch_dtype_size(t->dtype);
}

const void *torch_tensor_host_read(const torch_tensor *t)
{
    const char *host = torch_storage_host_read(t->storage);
    return host ? host + tensor_offset_bytes(t) : NULL;
}

double torch_get_elem(const torch_tensor *t, int64_t offset)
{
    if (torch_dtype_is_quant(t->dtype) || offset < 0 ||
        (uint64_t)offset >= t->storage->nbytes / torch_dtype_size(t->dtype)) {
        torch_set_error("element read is outside the storage or has an opaque dtype");
        return NAN;
    }
    const void *host = torch_storage_host_read(t->storage);
    if (!host)
        return NAN;
    if (t->dtype == TORCH_I64)
        return (double)((const int64_t *)host)[offset];
    return ((const float *)host)[offset];
}

void *torch_tensor_host_write(torch_tensor *t)
{
    torch_storage *s = t->storage;
    const void *current = torch_storage_host_read(s);
    if (!current)
        return NULL;
    if (s->immutable_host) {
        void *copy = malloc(s->nbytes ? s->nbytes : 1);
        if (!copy) {
            torch_set_error("could not copy immutable tensor storage");
            return NULL;
        }
        memcpy(copy, current, s->nbytes);
        if (s->release)
            s->release(s->owner);
        s->data = copy;
        s->release = NULL;
        s->owner = NULL;
        s->immutable_host = 0;
    }
    s->validity = TORCH_HOST_VALID;
    s->version++;
    return (char *)s->data + tensor_offset_bytes(t);
}

void *torch_tensor_data(const torch_tensor *t)
{
    return torch_tensor_host_write((torch_tensor *)t);
}

static int attach(torch_storage *s, torch_mem_category category)
{
    if (s->allocation_id) {
        if (s->category != (int)category) {
            torch_set_error("tensor backing already belongs to another arena category");
            return -1;
        }
        return 0;
    }
    torch_arena *arena = torch_arena_current();
    if (torch_arena_alloc(arena, s->nbytes ? s->nbytes : 1, category, &s->allocation_id))
        return -1;
    s->arena = arena;
    s->category = (int)category;
    s->device_ordinal = 0;
    return 0;
}

static int detach(torch_storage *s)
{
    if (torch_arena_free(s->arena, s->allocation_id))
        return -1;
    s->arena = NULL;
    s->allocation_id = 0;
    s->device_ordinal = -1;
    s->validity &= ~TORCH_DEVICE_VALID;
    return 0;
}

int torch_tensor_device_drop(torch_tensor *t)
{
    torch_storage *s = t->storage;
    if (!s->allocation_id)
        return 0;
    return torch_storage_host_read(s) ? detach(s) : -1;
}

int torch_tensor_device_read(const torch_tensor *t, torch_mem_category category,
                             torch_dptr *out)
{
    torch_storage *s = t->storage;
    *out = 0;
    if (!(s->validity & (TORCH_HOST_VALID | TORCH_DEVICE_VALID)) ||
        (s->validity & TORCH_DEVICE_WRITE)) {
        torch_set_error("tensor has no readable device source");
        return -1;
    }
    int new_backing = !s->allocation_id;
    if (attach(s, category))
        return -1;
    if (!(s->validity & TORCH_DEVICE_VALID)) {
        if (torch_arena_h2d(s->arena, s->allocation_id, 0, s->data, s->nbytes)) {
            if (new_backing)
                detach(s);
            return -1;
        }
        s->validity |= TORCH_DEVICE_VALID;
    }
    return torch_arena_pointer(s->arena, s->allocation_id, tensor_offset_bytes(t), 0, out);
}

int torch_tensor_device_write(torch_tensor *t, torch_mem_category category,
                              int preserve, torch_dptr *out)
{
    torch_storage *s = t->storage;
    if (s->validity & TORCH_DEVICE_WRITE) {
        torch_set_error("device write is already pending");
        return -1;
    }
    if (torch_dtype_is_quant(t->dtype)) {
        torch_set_error("device writes to packed quantized weights are unsupported");
        return -1;
    }
    if (preserve || t->offset || !torch_tensor_is_contiguous(t) ||
        (size_t)torch_tensor_numel(t) * torch_dtype_size(t->dtype) != s->nbytes) {
        if (torch_tensor_device_read(t, category, out))
            return -1;
    } else if (attach(s, category) ||
               torch_arena_pointer(s->arena, s->allocation_id, 0, 0, out)) {
        return -1;
    }
    s->validity = (s->validity & TORCH_HOST_VALID) | TORCH_DEVICE_WRITE;
    return 0;
}

void torch_tensor_device_abort(torch_tensor *t)
{
    t->storage->validity &= ~TORCH_DEVICE_WRITE;
}

int torch_tensor_device_commit(torch_tensor *t)
{
    torch_storage *s = t->storage;
    if (!(s->validity & TORCH_DEVICE_WRITE)) {
        torch_set_error("device write must be prepared before commit");
        return -1;
    }
    torch_dptr ignored;
    if (torch_arena_pointer(s->arena, s->allocation_id, 0, 0, &ignored))
        return -1;
    s->validity = TORCH_DEVICE_VALID;
    s->version++;
    return 0;
}
