/*
 * tensor.c - storage/refcount, factories, views and shape ops.
 * Device and host copies share validity across views (see tensor_storage.c).
 */
#include "torch_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>

static char errbuf[256];

const char *torch_last_error(void)
{
    return errbuf;
}

void torch_set_error(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(errbuf, sizeof(errbuf), fmt, ap);
    va_end(ap);
}

size_t torch_dtype_size(torch_dtype dt)
{
    return dt == TORCH_I64 ? 8 : 4;
}

int64_t torch_tensor_numel(const torch_tensor *t)
{
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++)
        n *= t->shape[i];
    return n;
}

int torch_tensor_is_contiguous(const torch_tensor *t)
{
    int64_t acc = 1;
    for (int i = t->ndim - 1; i >= 0; i--) {
        if (t->shape[i] != 1 && t->strides[i] != acc)
            return 0;
        acc *= t->shape[i];
    }
    return 1;
}

int64_t torch_tensor_flat_offset(const torch_tensor *t, const int64_t *idx)
{
    int64_t off = t->offset;
    for (int i = 0; i < t->ndim; i++)
        off += idx[i] * t->strides[i];
    return off;
}

double torch_tensor_get(const torch_tensor *t, int64_t i)
{
    if (i < 0 || i >= torch_tensor_numel(t)) {
        torch_set_error("logical element index is outside the tensor");
        return NAN;
    }
    int64_t off;
    if (torch_tensor_is_contiguous(t)) {
        off = t->offset + i;
    } else {
        int64_t idx[TORCH_MAX_DIMS];
        int64_t rem = i;
        for (int d = t->ndim - 1; d >= 0; d--) {
            idx[d] = rem % t->shape[d];
            rem /= t->shape[d];
        }
        off = torch_tensor_flat_offset(t, idx);
    }
    return torch_get_elem(t, off);
}

static void storage_release(torch_storage *s)
{
    if (--s->refcount > 0)
        return;
    if (s->allocation_id)
        torch_arena_free(s->arena, s->allocation_id);
    if (s->release)
        s->release(s->owner);
    else
        free(s->data);
    free(s);
}

static torch_storage *storage_alloc(size_t nbytes, int with_host)
{
    torch_storage *s = calloc(1, sizeof(*s));
    if (!s) {
        torch_set_error("out of memory (storage)");
        return NULL;
    }
    if (with_host) {
        s->data = calloc(1, nbytes ? nbytes : 1);
        if (!s->data) {
            free(s);
            torch_set_error("out of memory (%zu bytes)", nbytes);
            return NULL;
        }
        s->validity = TORCH_HOST_VALID;
    }
    s->nbytes = nbytes;
    s->refcount = 1;
    s->device_ordinal = -1;
    return s;
}

static void contiguous_strides(int ndim, const int64_t *shape, int64_t *strides)
{
    int64_t acc = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        strides[i] = acc;
        acc *= shape[i];
    }
}

static int check_shape(int ndim, const int64_t *shape, int64_t *numel)
{
    if (ndim < 0 || ndim > TORCH_MAX_DIMS) {
        torch_set_error("ndim %d out of range 0..%d", ndim, TORCH_MAX_DIMS);
        return -1;
    }
    int64_t product = 1;
    int empty = 0;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] < 0) {
            torch_set_error("negative size in dim %d", i);
            return -1;
        }
        if (shape[i] == 0) {
            empty = 1;
        } else {
            /* Every nonzero partial product must fit, including strides
             * of an empty tensor whose zero-length dimension comes first. */
            if (product > INT64_MAX / shape[i]) {
                torch_set_error("shape product exceeds int64");
                return -1;
            }
            product *= shape[i];
        }
    }
    *numel = empty ? 0 : product;
    return 0;
}

static int tensor_bytes(torch_dtype dt, int64_t n, size_t *bytes)
{
    uint64_t units = (uint64_t)n;
    size_t unit_bytes = torch_dtype_size(dt);
    if (torch_dtype_is_quant(dt)) {
        if (n % 256) {
            torch_set_error("quantized storage requires a whole number of blocks");
            return -1;
        }
        units /= 256;
        unit_bytes = torch_quant_nbytes(dt, 256);
    }
    if (units > SIZE_MAX / unit_bytes) {
        torch_set_error("tensor byte count exceeds size_t");
        return -1;
    }
    *bytes = (size_t)units * unit_bytes;
    return 0;
}

static torch_tensor *tensor_new(torch_dtype dt, torch_device dev,
                                int ndim, const int64_t *shape, int with_host)
{
    if (torch_dtype_is_quant(dt)) {
        torch_set_error("packed quantized storage must be created from a blob");
        return NULL;
    }
    int64_t n;
    size_t bytes;
    if (check_shape(ndim, shape, &n) || tensor_bytes(dt, n, &bytes))
        return NULL;
    torch_storage *s = storage_alloc(bytes, with_host);
    if (!s)
        return NULL;
    torch_tensor *t = calloc(1, sizeof(*t));
    if (!t) {
        storage_release(s);
        torch_set_error("out of memory (tensor)");
        return NULL;
    }
    t->dtype = dt;
    t->device = dev;
    t->ndim = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int64_t));
    contiguous_strides(ndim, shape, t->strides);
    t->storage = s;
    t->refcount = 1;
    return t;
}

torch_tensor *torch_tensor_new(torch_dtype dt, torch_device dev,
                               int ndim, const int64_t *shape)
{
    return tensor_new(dt, dev, ndim, shape, 1);
}

torch_tensor *torch_tensor_new_device(torch_dtype dt, int ndim, const int64_t *shape)
{
    return tensor_new(dt, TORCH_KUDA, ndim, shape, 0);
}

torch_tensor *torch_tensor_view(torch_dtype dt, torch_device dev,
                                int ndim, const int64_t *shape,
                                const int64_t *strides, int64_t offset,
                                torch_storage *storage)
{
    int64_t n;
    size_t bytes;
    if (check_shape(ndim, shape, &n) || tensor_bytes(dt, n, &bytes))
        return NULL;
    if (offset < 0 || bytes > storage->nbytes) {
        torch_set_error("view is outside its storage");
        return NULL;
    }
    if (torch_dtype_is_quant(dt)) {
        int64_t expected[TORCH_MAX_DIMS];
        contiguous_strides(ndim, shape, expected);
        if (offset || memcmp(expected, strides, (size_t)ndim * sizeof(strides[0]))) {
            torch_set_error("quantized weights require an unoffset contiguous view");
            return NULL;
        }
    } else {
        size_t elements = storage->nbytes / torch_dtype_size(dt);
        if (!n && (uint64_t)offset > elements)
            offset = (int64_t)elements; /* no elements are accessed by empty views */
        uint64_t last = offset;
        for (int d = 0; d < ndim; ++d) {
            if (strides[d] < 0 ||
                (n && strides[d] && (uint64_t)(shape[d] - 1) > (INT64_MAX - last) / strides[d])) {
                torch_set_error("view stride is negative or overflows the offset");
                return NULL;
            }
            if (n)
                last += (uint64_t)(shape[d] - 1) * strides[d];
        }
        if (n && last >= elements) {
            torch_set_error("view is outside its storage");
            return NULL;
        }
    }
    torch_tensor *t = calloc(1, sizeof(*t));
    if (!t) {
        torch_set_error("out of memory (view)");
        return NULL;
    }
    t->dtype = dt;
    t->device = dev;
    t->ndim = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int64_t));
    memcpy(t->strides, strides, (size_t)ndim * sizeof(int64_t));
    t->offset = offset;
    t->storage = storage;
    storage->refcount++;
    t->refcount = 1;
    return t;
}

void torch_tensor_retain(torch_tensor *t)
{
    if (t)
        t->refcount++;
}

void torch_tensor_release(torch_tensor *t)
{
    if (!t || --t->refcount > 0)
        return;
    storage_release(t->storage);
    free(t);
}

torch_tensor *torch_tensor_clone(const torch_tensor *t)
{
    if (torch_dtype_is_quant(t->dtype)) {
        /* opaque weight blob: copy the raw super-blocks, not elements */
        int64_t n = torch_tensor_numel(t);
        size_t nb = torch_quant_nbytes(t->dtype, n);
        void *buf = malloc(nb ? nb : 1);
        if (!buf) {
            torch_set_error("out of memory (quant clone)");
            return NULL;
        }
        const void *src = torch_tensor_host_read(t);
        if (!src) {
            free(buf);
            return NULL;
        }
        memcpy(buf, src, nb);
        torch_tensor *copy = torch_from_blob(t->dtype, t->device, t->ndim, t->shape,
                                             buf, nb, free, buf);
        if (!copy)
            free(buf);
        return copy;
    }
    torch_tensor *c = t->device == TORCH_KUDA && t->storage->allocation_id &&
                      torch_tensor_numel(t)
        ? torch_tensor_new_device(t->dtype, t->ndim, t->shape)
        : torch_tensor_new(t->dtype, t->device, t->ndim, t->shape);
    if (!c)
        return NULL;
    if (torch_copy_(c, t) != 0) {
        torch_tensor_release(c);
        return NULL;
    }
    return c;
}

torch_tensor *torch_tensor_contiguous(const torch_tensor *t)
{
    if (torch_tensor_is_contiguous(t)) {
        torch_tensor_retain((torch_tensor *)t);
        return (torch_tensor *)t;
    }
    return torch_tensor_clone(t);
}

torch_tensor *torch_tensor_to(const torch_tensor *t, torch_device dev)
{
    if (torch_arena_current() && dev == TORCH_KUDA && !torch_dtype_is_quant(t->dtype)) {
        torch_dptr unused;
        torch_mem_category category = t->storage->allocation_id
            ? (torch_mem_category)t->storage->category : TORCH_MEM_WORKSPACE;
        if (torch_tensor_device_read(t, category, &unused))
            return NULL;
    }
    if (t->device == dev) {
        torch_tensor_retain((torch_tensor *)t);
        return (torch_tensor *)t;
    }
    if (torch_dtype_is_quant(t->dtype)) {
        /* host-master weight blob: retag the device, share the storage */
        return torch_tensor_view(t->dtype, dev, t->ndim, t->shape,
                                 t->strides, t->offset, t->storage);
    }
    if (torch_arena_current() && dev == TORCH_KUDA) {
        return torch_tensor_view(t->dtype, dev, t->ndim, t->shape,
                                 t->strides, t->offset, t->storage);
    }
    if (t->storage->allocation_id && dev == TORCH_CPU) {
        torch_tensor *copy = torch_tensor_new(t->dtype, dev, t->ndim, t->shape);
        if (copy && torch_copy_(copy, t)) {
            torch_tensor_release(copy);
            return NULL;
        }
        return copy;
    }
    torch_tensor *c = torch_tensor_clone(t);
    if (c)
        c->device = dev;
    return c;
}

/* --- factories ---------------------------------------------------------- */

torch_tensor *torch_full(torch_dtype dt, torch_device dev, int ndim,
                         const int64_t *shape, double value)
{
    torch_tensor *t = torch_tensor_new(dt, dev, ndim, shape);
    if (!t)
        return NULL;
    torch_fill_(t, value);
    return t;
}

torch_tensor *torch_zeros(torch_dtype dt, torch_device dev, int ndim,
                          const int64_t *shape)
{
    return torch_full(dt, dev, ndim, shape, 0.0);
}

torch_tensor *torch_ones(torch_dtype dt, torch_device dev, int ndim,
                         const int64_t *shape)
{
    return torch_full(dt, dev, ndim, shape, 1.0);
}

torch_tensor *torch_scalar(torch_dtype dt, torch_device dev, double value)
{
    return torch_full(dt, dev, 0, NULL, value);
}

torch_tensor *torch_arange(torch_device dev, double start, double end,
                           double step)
{
    if (step == 0.0) {
        torch_set_error("arange: step must be nonzero");
        return NULL;
    }
    double span = (end - start) / step;
    if (span < 0)
        span = 0;
    int64_t n = (int64_t)ceil(span);
    torch_tensor *t = torch_tensor_new(TORCH_F32, dev, 1, &n);
    if (!t)
        return NULL;
    float *p = torch_tensor_host_write(t);
    for (int64_t i = 0; i < n; i++)
        p[i] = (float)(start + (double)i * step);
    return t;
}

/* xorshift64* + Box-Muller; NOT MT19937 (documented deviation: streams are
 * reproducible across devices but do not match upstream torch values). */
static uint64_t rng_state = 0x853c49e6748fea9bULL;

void torch_manual_seed(uint64_t seed)
{
    rng_state = seed ? seed : 0x853c49e6748fea9bULL;
}

static double rng_uniform(void)
{
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    uint64_t r = x * 0x2545f4914f6cdd1dULL;
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

torch_tensor *torch_randn(torch_device dev, int ndim, const int64_t *shape)
{
    torch_tensor *t = torch_tensor_new(TORCH_F32, dev, ndim, shape);
    if (!t)
        return NULL;
    int64_t n = torch_tensor_numel(t);
    float *p = torch_tensor_host_write(t);
    for (int64_t i = 0; i < n; i += 2) {
        double u1 = rng_uniform();
        double u2 = rng_uniform();
        if (u1 < 1e-12)
            u1 = 1e-12;
        double r = sqrt(-2.0 * log(u1));
        p[i] = (float)(r * cos(2.0 * 3.14159265358979323846 * u2));
        if (i + 1 < n)
            p[i + 1] = (float)(r * sin(2.0 * 3.14159265358979323846 * u2));
    }
    return t;
}

torch_tensor *torch_from_blob(torch_dtype dt, torch_device dev, int ndim,
                              const int64_t *shape, void *data, size_t nbytes,
                              void (*release)(void *), void *owner)
{
    int64_t n;
    size_t need;
    if (check_shape(ndim, shape, &n) || tensor_bytes(dt, n, &need))
        return NULL;
    if (need > nbytes) {
        torch_set_error("from_blob: buffer too small");
        return NULL;
    }
    torch_storage *s = calloc(1, sizeof(*s));
    torch_tensor *t = calloc(1, sizeof(*t));
    if (!s || !t) {
        free(s);
        free(t);
        torch_set_error("out of memory (from_blob)");
        return NULL;
    }
    s->data = data;
    s->nbytes = need;
    s->refcount = 1;
    s->device_ordinal = -1;
    s->validity = TORCH_HOST_VALID;
    s->release = release;
    s->owner = owner;
    t->dtype = dt;
    t->device = dev;
    t->ndim = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int64_t));
    contiguous_strides(ndim, shape, t->strides);
    t->storage = s;
    t->refcount = 1;
    return t;
}

/* --- shape ops ---------------------------------------------------------- */

torch_tensor *torch_reshape(const torch_tensor *t, int ndim,
                            const int64_t *shape)
{
    if (ndim < 0 || ndim > TORCH_MAX_DIMS) {
        torch_set_error("reshape: ndim %d out of range", ndim);
        return NULL;
    }
    int64_t n = 1, unknown = -1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] == -1) {
            if (unknown >= 0) {
                torch_set_error("reshape: more than one -1");
                return NULL;
            }
            unknown = i;
        }
    }
    int64_t total = torch_tensor_numel(t);
    int64_t fixed[TORCH_MAX_DIMS];
    memcpy(fixed, shape, (size_t)ndim * sizeof(int64_t));
    if (unknown >= 0)
        fixed[unknown] = 1;
    if (check_shape(ndim, fixed, &n))
        return NULL;
    if (unknown >= 0) {
        if (n == 0 || total % n != 0) {
            torch_set_error("reshape: cannot infer dim");
            return NULL;
        }
        fixed[unknown] = total / n;
        n = total;
    }
    if (n != total) {
        torch_set_error("reshape: numel mismatch (%lld vs %lld)",
                        (long long)n, (long long)total);
        return NULL;
    }
    if (check_shape(ndim, fixed, &n))
        return NULL;
    if (torch_tensor_is_contiguous(t)) {
        int64_t strides[TORCH_MAX_DIMS];
        contiguous_strides(ndim, fixed, strides);
        return torch_tensor_view(t->dtype, t->device, ndim, fixed, strides,
                                 t->offset, t->storage);
    }
    torch_tensor *c = torch_tensor_clone(t);
    if (!c)
        return NULL;
    torch_tensor *r = torch_reshape(c, ndim, fixed);
    torch_tensor_release(c);
    return r;
}

static int norm_dim(const torch_tensor *t, int dim)
{
    if (dim < 0)
        dim += t->ndim;
    return dim;
}

torch_tensor *torch_transpose(const torch_tensor *t, int d0, int d1)
{
    d0 = norm_dim(t, d0);
    d1 = norm_dim(t, d1);
    if (d0 < 0 || d0 >= t->ndim || d1 < 0 || d1 >= t->ndim) {
        torch_set_error("transpose: dim out of range");
        return NULL;
    }
    int64_t shape[TORCH_MAX_DIMS], strides[TORCH_MAX_DIMS];
    memcpy(shape, t->shape, (size_t)t->ndim * sizeof(int64_t));
    memcpy(strides, t->strides, (size_t)t->ndim * sizeof(int64_t));
    int64_t tmp = shape[d0]; shape[d0] = shape[d1]; shape[d1] = tmp;
    tmp = strides[d0]; strides[d0] = strides[d1]; strides[d1] = tmp;
    return torch_tensor_view(t->dtype, t->device, t->ndim, shape, strides,
                             t->offset, t->storage);
}

torch_tensor *torch_permute(const torch_tensor *t, const int *dims)
{
    int seen[TORCH_MAX_DIMS] = {0};
    int64_t shape[TORCH_MAX_DIMS], strides[TORCH_MAX_DIMS];
    for (int i = 0; i < t->ndim; i++) {
        int d = dims[i] < 0 ? dims[i] + t->ndim : dims[i];
        if (d < 0 || d >= t->ndim || seen[d]) {
            torch_set_error("permute: invalid permutation");
            return NULL;
        }
        seen[d] = 1;
        shape[i] = t->shape[d];
        strides[i] = t->strides[d];
    }
    return torch_tensor_view(t->dtype, t->device, t->ndim, shape, strides,
                             t->offset, t->storage);
}

torch_tensor *torch_select(const torch_tensor *t, int dim, int64_t index)
{
    dim = norm_dim(t, dim);
    if (dim < 0 || dim >= t->ndim || t->ndim == 0) {
        torch_set_error("select: dim out of range");
        return NULL;
    }
    if (index < 0)
        index += t->shape[dim];
    if (index < 0 || index >= t->shape[dim]) {
        torch_set_error("select: index %lld out of range", (long long)index);
        return NULL;
    }
    int64_t shape[TORCH_MAX_DIMS], strides[TORCH_MAX_DIMS];
    int nd = 0;
    for (int i = 0; i < t->ndim; i++) {
        if (i == dim)
            continue;
        shape[nd] = t->shape[i];
        strides[nd] = t->strides[i];
        nd++;
    }
    int64_t offset = t->offset;
    if (torch_tensor_numel(t))
        offset += index * t->strides[dim];
    return torch_tensor_view(t->dtype, t->device, nd, shape, strides,
                             offset, t->storage);
}

torch_tensor *torch_slice(const torch_tensor *t, int dim, int64_t start,
                          int64_t end, int64_t step)
{
    dim = norm_dim(t, dim);
    if (dim < 0 || dim >= t->ndim || step <= 0) {
        torch_set_error("slice: bad dim or step");
        return NULL;
    }
    int64_t n = t->shape[dim];
    if (start < 0)
        start += n;
    if (end < 0)
        end += n;
    if (start < 0)
        start = 0;
    if (start > n)
        start = n;
    if (end > n)
        end = n;
    if (end < start)
        end = start;
    int64_t shape[TORCH_MAX_DIMS], strides[TORCH_MAX_DIMS];
    memcpy(shape, t->shape, (size_t)t->ndim * sizeof(int64_t));
    memcpy(strides, t->strides, (size_t)t->ndim * sizeof(int64_t));
    int64_t length = end - start;
    shape[dim] = length ? 1 + (length - 1) / step : 0;
    if (shape[dim] > 1) {
        if (t->strides[dim] > INT64_MAX / step) {
            torch_set_error("slice stride exceeds int64");
            return NULL;
        }
        strides[dim] = t->strides[dim] * step;
    }
    if (!shape[dim] || !torch_tensor_numel(t))
        start = 0; /* The offset of an empty slice is immaterial. */
    return torch_tensor_view(t->dtype, t->device, t->ndim, shape, strides,
                             t->offset + start * t->strides[dim], t->storage);
}

torch_tensor *torch_flatten(const torch_tensor *t, int start, int end)
{
    if (t->ndim == 0)
        return torch_reshape(t, 1, (int64_t[]){1});
    start = norm_dim(t, start);
    end = norm_dim(t, end);
    if (start < 0 || start >= t->ndim || end < start || end >= t->ndim) {
        torch_set_error("flatten: bad dim range");
        return NULL;
    }
    int64_t shape[TORCH_MAX_DIMS];
    int nd = 0;
    for (int i = 0; i < start; i++)
        shape[nd++] = t->shape[i];
    int64_t mid = 1;
    for (int i = start; i <= end; i++)
        mid *= t->shape[i];
    shape[nd++] = mid;
    for (int i = end + 1; i < t->ndim; i++)
        shape[nd++] = t->shape[i];
    return torch_reshape(t, nd, shape);
}

torch_tensor *torch_cat(torch_tensor *const *ts, int n, int dim)
{
    if (n <= 0) {
        torch_set_error("cat: empty list");
        return NULL;
    }
    torch_dtype dt = ts[0]->dtype;
    torch_device dev = ts[0]->device;
    int ndim = ts[0]->ndim;
    for (int i = 1; i < n; i++) {
        if (ts[i]->device > dev)
            dev = ts[i]->device;
        if (ts[i]->dtype != dt || ts[i]->ndim != ndim) {
            torch_set_error("cat: dtype/ndim mismatch");
            return NULL;
        }
    }
    dim = norm_dim(ts[0], dim);
    if (ndim == 0)
        dim = 0; /* scalars stack into 1-D */
    if (dim < 0 || dim >= (ndim ? ndim : 1)) {
        torch_set_error("cat: dim out of range");
        return NULL;
    }
    int64_t shape[TORCH_MAX_DIMS];
    if (ndim == 0) {
        shape[0] = n;
        ndim = 1;
    } else {
        memcpy(shape, ts[0]->shape, (size_t)ndim * sizeof(int64_t));
        shape[dim] = 0;
        for (int i = 0; i < n; i++) {
            for (int d = 0; d < ndim; d++) {
                if (d != dim && ts[i]->shape[d] != ts[0]->shape[d]) {
                    torch_set_error("cat: shape mismatch outside dim %d", dim);
                    return NULL;
                }
            }
            if (shape[dim] > INT64_MAX - ts[i]->shape[dim]) {
                torch_set_error("cat size exceeds int64");
                return NULL;
            }
            shape[dim] += ts[i]->shape[dim];
        }
    }
    torch_tensor *out = torch_tensor_new(dt, dev, ndim, shape);
    if (!out)
        return NULL;
    int64_t start = 0;
    for (int i = 0; i < n; ++i) {
        int scalar = ts[i]->ndim == 0;
        int64_t end = start + (scalar ? 1 : ts[i]->shape[dim]);
        torch_tensor *part = scalar ? torch_select(out, 0, start)
                                    : torch_slice(out, dim, start, end, 1);
        if (!part || torch_copy_(part, ts[i])) {
            torch_tensor_release(part);
            torch_tensor_release(out);
            return NULL;
        }
        torch_tensor_release(part);
        start = end;
    }
    return out;
}

/* --- in-place ----------------------------------------------------------- */

int torch_fill_(torch_tensor *t, double value)
{
    if (torch_dtype_is_quant(t->dtype)) {
        torch_set_error("fill_: quantized weights are opaque");
        return -1;
    }
    int64_t n = torch_tensor_numel(t);
    void *host = torch_tensor_host_write(t);
    if (!host)
        return -1;
    if (torch_tensor_is_contiguous(t)) {
        if (t->dtype == TORCH_I64) {
            int64_t *p = host;
            for (int64_t i = 0; i < n; i++)
                p[i] = (int64_t)value;
        } else {
            float *p = host;
            for (int64_t i = 0; i < n; i++)
                p[i] = (float)value;
        }
        return 0;
    }
    int64_t idx[TORCH_MAX_DIMS] = {0};
    for (int64_t i = 0; i < n; i++) {
        int64_t off = torch_tensor_flat_offset(t, idx) - t->offset;
        if (t->dtype == TORCH_I64)
            ((int64_t *)host)[off] = (int64_t)value;
        else
            ((float *)host)[off] = (float)value;
        for (int d = t->ndim - 1; d >= 0; d--) {
            if (++idx[d] < t->shape[d])
                break;
            idx[d] = 0;
        }
    }
    return 0;
}

int torch_zero_(torch_tensor *t)
{
    return torch_fill_(t, 0.0);
}

static int64_t last_element(const torch_tensor *t)
{
    /* All offsets of nonempty views were checked when constructed. */
    int64_t last = t->offset;
    for (int d = 0; d < t->ndim; ++d)
        last += (t->shape[d] - 1) * t->strides[d];
    return last;
}

static int device_copy(torch_tensor *dst, const torch_tensor *src, const int64_t *ss)
{
    torch_storage *ds = dst->storage, *s = src->storage;
    torch_mem_category source_category = s->allocation_id
        ? (torch_mem_category)s->category : TORCH_MEM_WORKSPACE;
    torch_mem_category dest_category = ds->allocation_id
        ? (torch_mem_category)ds->category : TORCH_MEM_WORKSPACE;
    torch_dptr ignored;
    if (torch_tensor_device_read(src, source_category, &ignored) ||
        torch_tensor_device_write(dst, dest_category, 0, &ignored))
        return -1;
    /* Coalesce the contiguous suffix of both views. Remaining dimensions
     * issue bounded D2D copies at the original storage offsets. */
    int outer = dst->ndim;
    int64_t run = 1;
    while (outer > 0) {
        int d = outer - 1;
        if (dst->shape[d] != 1 && (dst->strides[d] != run || ss[d] != run))
            break;
        run *= dst->shape[d];
        --outer;
    }
    const size_t es = torch_dtype_size(dst->dtype);
    int64_t idx[TORCH_MAX_DIMS] = {0};
    int64_t rows = torch_tensor_numel(dst) / run;
    for (int64_t row = 0; row < rows; ++row) {
        int64_t from = src->offset, to = dst->offset;
        for (int d = 0; d < outer; ++d) {
            from += idx[d] * ss[d];
            to += idx[d] * dst->strides[d];
        }
        if (torch_arena_d2d(ds->arena, ds->allocation_id, (size_t)to * es,
                            s->allocation_id, (size_t)from * es, (size_t)run * es)) {
            torch_tensor_device_abort(dst);
            return -1;
        }
        for (int d = outer - 1; d >= 0; --d) {
            if (++idx[d] < dst->shape[d])
                break;
            idx[d] = 0;
        }
    }
    return torch_tensor_device_commit(dst);
}

int torch_copy_(torch_tensor *dst, const torch_tensor *src)
{
    if (torch_dtype_is_quant(dst->dtype) || torch_dtype_is_quant(src->dtype)) {
        torch_set_error("copy_: quantized weights are opaque");
        return -1;
    }
    /* broadcast src onto dst's shape */
    if (src->ndim > dst->ndim) {
        torch_set_error("copy_: cannot broadcast to fewer dims");
        return -1;
    }
    int64_t ss[TORCH_MAX_DIMS];
    int pad = dst->ndim - src->ndim;
    for (int i = 0; i < dst->ndim; i++) {
        int64_t sz = i < pad ? 1 : src->shape[i - pad];
        int64_t st = i < pad ? 0 : src->strides[i - pad];
        if (sz != dst->shape[i] && sz != 1) {
            torch_set_error("copy_: shape mismatch");
            return -1;
        }
        ss[i] = sz == 1 ? 0 : st;
    }
    int64_t n = torch_tensor_numel(dst);
    if (!n)
        return 0;
    if (dst->storage == src->storage) {
        int identical = dst->dtype == src->dtype && dst->offset == src->offset;
        for (int d = 0; d < dst->ndim; ++d)
            if (dst->shape[d] > 1 && dst->strides[d] != ss[d])
                identical = 0;
        if (identical)
            return 0;
        if (dst->dtype != src->dtype ||
            (dst->offset <= last_element(src) && src->offset <= last_element(dst))) {
            torch_set_error("copy_: overlapping views of the same storage");
            return -1;
        }
    }
    if (dst->device == TORCH_KUDA && dst->dtype == src->dtype &&
        (dst->storage->allocation_id || src->storage->allocation_id))
        return device_copy(dst, src, ss);

    const char *source = torch_tensor_host_read(src);
    if (!source)
        return -1;
    char *target = torch_tensor_host_write(dst);
    if (!target)
        return -1;
    if (dst->storage == src->storage)
        source = torch_tensor_host_read(src);
    size_t dst_size = torch_dtype_size(dst->dtype);
    size_t src_size = torch_dtype_size(src->dtype);
    if (dst->dtype == src->dtype && torch_tensor_numel(src) == n &&
        torch_tensor_is_contiguous(dst) && torch_tensor_is_contiguous(src)) {
        memcpy(target, source, (size_t)n * dst_size);
        return 0;
    }
    int64_t idx[TORCH_MAX_DIMS] = {0};
    for (int64_t i = 0; i < n; i++) {
        int64_t doff = torch_tensor_flat_offset(dst, idx) - dst->offset;
        int64_t soff = 0;
        for (int d = 0; d < dst->ndim; ++d)
            soff += idx[d] * ss[d];
        if (dst->dtype == src->dtype)
            memcpy(target + (size_t)doff * dst_size, source + (size_t)soff * src_size, dst_size);
        else if (dst->dtype == TORCH_I64)
            ((int64_t *)target)[doff] = (int64_t)((const float *)source)[soff];
        else
            ((float *)target)[doff] = (float)((const int64_t *)source)[soff];
        for (int d = dst->ndim - 1; d >= 0; d--) {
            if (++idx[d] < dst->shape[d])
                break;
            idx[d] = 0;
        }
    }
    return 0;
}
