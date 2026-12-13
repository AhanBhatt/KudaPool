/* Private device ABI. Link exactly one adapter. The owner thread initializes
 * one context/module/stream and must close it after releasing all buffers. */
#ifndef TORCH_DEVICE_BACKEND_H
#define TORCH_DEVICE_BACKEND_H

#include "torch.h"

typedef struct {
    const char *backend;             /* sim, kuda, or cuda-host */
    char name[128];
    int major, minor;                /* physical SM version for cuda-host */
    int driver_version, toolkit_version;
} torch_device_info;

typedef struct torch_kernel_handle *torch_kernel;

/* Return 0 on success, otherwise -1 with torch_last_error() set. */
int device_open(torch_device_info *info);
int device_check_owner(void);
int device_close(void);
int device_mem_info(size_t *free_bytes, size_t *total_bytes);
int device_alloc(size_t bytes, torch_dptr *out);
int device_free(torch_dptr ptr);
int device_h2d(torch_dptr dst, const void *src, size_t bytes);
int device_d2h(void *dst, torch_dptr src, size_t bytes);
int device_d2d(torch_dptr dst, torch_dptr src, size_t bytes);
int device_zero(torch_dptr dst, size_t bytes);
int device_lookup(const char *name, torch_kernel *out);
int device_sync(void);
/* Synchronous. Optional elapsed_ms measures only the launch between events. */
int device_launch(torch_kernel fn, unsigned grid, unsigned block,
                  void **params, float *elapsed_ms);

/* Common entry points for dispatch and host diagnostics. */
const torch_device_info *torch_backend_info(void);
int torch_backend_close(void);
unsigned long long torch_backend_launch_count(void);
int torch_backend_launch(const char *name, int grid, int block,
                         void **params, float *elapsed_ms);

#endif
