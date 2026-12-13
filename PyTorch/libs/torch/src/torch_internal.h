/*
 * torch_internal.h - CPU implementations consumed by dispatch.c.
 * Not installed; only the libtorch sources include this.
 */
#ifndef TORCH_INTERNAL_H
#define TORCH_INTERNAL_H

#include "torch.h"
#include "device_memory.h"

enum { TORCH_HOST_VALID = 1, TORCH_DEVICE_VALID = 2, TORCH_DEVICE_WRITE = 4 };
const void *torch_storage_host_read(torch_storage *storage);
/* Checked host read at a physical element offset into the base storage. */
double torch_get_elem(const torch_tensor *t, int64_t offset);
/* Content is undefined until the first successful device write commits. */
torch_tensor *torch_tensor_new_device(torch_dtype dt, int ndim, const int64_t *shape);
int torch_tensor_device_read(const torch_tensor *t, torch_mem_category category,
                             torch_dptr *out);
/* A successful synchronous writer must commit before the result is read.
 * preserve=0 is honored only for a proven full-storage overwrite. */
int torch_tensor_device_write(torch_tensor *t, torch_mem_category category,
                              int preserve, torch_dptr *out);
int torch_tensor_device_commit(torch_tensor *t);
void torch_tensor_device_abort(torch_tensor *t);
int torch_tensor_device_drop(torch_tensor *t);

enum {
    OP_ADD, OP_SUB, OP_MUL, OP_DIV,
    OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE
};

enum {
    UN_NEG, UN_ABS, UN_EXP, UN_LOG, UN_SQRT, UN_TANH, UN_SIGMOID,
    UN_RELU, UN_GELU, UN_SILU
};

enum { RED_SUM, RED_MEAN, RED_MAX, RED_MIN, RED_ARGMAX };

torch_tensor *torch_cpu_binary(const torch_tensor *a, const torch_tensor *b,
                               int op);
torch_tensor *torch_cpu_unary(const torch_tensor *t, int op);
torch_tensor *torch_cpu_matmul(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_cpu_linear(const torch_tensor *x, const torch_tensor *w,
                               const torch_tensor *bias);
torch_tensor *torch_cpu_reduce(const torch_tensor *t, int dim, int keepdim,
                               int op);
torch_tensor *torch_cpu_softmax(const torch_tensor *t, int dim);
torch_tensor *torch_cpu_layer_norm(const torch_tensor *t, int64_t cols,
                                   const torch_tensor *gamma,
                                   const torch_tensor *beta, double eps);
torch_tensor *torch_cpu_rms_norm(const torch_tensor *t,
                                 const torch_tensor *gamma, double eps);

#endif /* TORCH_INTERNAL_H */
