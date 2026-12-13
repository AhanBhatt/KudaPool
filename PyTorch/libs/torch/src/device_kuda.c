/* Portable KUDA adapter. libkuda owns the current context process-wide.
 * The host simulator enforces a single owner thread. EwokOS uses the
 * existing single-threaded caller and does not require pthreads. */
#include "device_backend.h"
#include <kuda.h>
#include <kuda_sim.h>
#include <stdlib.h>
#include <string.h>
#ifdef KUDA_SIM
#include <pthread.h>
static pthread_t owner;
#endif

static CUcontext ctx;
static CUstream stream;
static CUmodule module;

static int checked(CUresult r, const char *what)
{
    if (r == KUDA_SUCCESS)
        return 0;
    const char *s = NULL;
    kuGetErrorString(r, &s);
    torch_set_error("kuda: %s failed: %s (%d)", what, s ? s : "?", (int)r);
    return -1;
}

int device_check_owner(void)
{
    if (!ctx) {
        torch_set_error("kuda: device is closed");
        return -1;
    }
#ifdef KUDA_SIM
    if (!pthread_equal(owner, pthread_self())) {
        torch_set_error("kuda: operation requires the device owner thread");
        return -1;
    }
#endif
    CUcontext current;
    if (checked(kuCtxGetCurrent(&current), "kuCtxGetCurrent"))
        return -1;
    if (current != ctx) {
        torch_set_error("kuda: device context is not current");
        return -1;
    }
    return 0;
}

int device_open(torch_device_info *info)
{
    if (ctx || !info)
        return checked(KUDA_ERROR_INVALID_VALUE, "device_open");
    int count;
    CUdevice dev;
    torch_device_info id = {0};
    if (checked(kuInit(0), "kuInit") ||
        checked(kuDeviceGetCount(&count), "kuDeviceGetCount"))
        return -1;
    if (!count)
        return checked(KUDA_ERROR_NO_DEVICE, "device_open");
    if (checked(kuDeviceGet(&dev, 0), "kuDeviceGet") ||
        checked(kuDeviceGetName(id.name, sizeof(id.name), dev), "kuDeviceGetName") ||
        checked(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate"))
        return -1;
    if (checked(kuStreamCreate(&stream, KU_STREAM_DEFAULT), "kuStreamCreate"))
        goto fail;
    /* Even a BSP build may select libkuda's CPU simulator at run time. */
    if (strstr(id.name, "sim")) {
        id.backend = "sim";
        if (checked(kuModuleLoadData(&module, &kuda_sim_module_ops),
                    "kuModuleLoadData(sim ops)"))
            goto fail;
    } else {
        id.backend = "kuda";
        const char *image = getenv("TORCH_KUDA_IMAGE");
        if (!image || !*image)
            image = "/apps/kuda/cubin/ops.cubin";
        if (checked(kuModuleLoad(&module, image), image))
            goto fail;
    }
#ifdef KUDA_SIM
    owner = pthread_self();
#endif
    *info = id;
    return 0;

fail:
    kuCtxDestroy(ctx); /* libkuda also destroys all child handles. */
    ctx = NULL;
    stream = NULL;
    module = NULL;
    return -1;
}

int device_close(void)
{
    if (!ctx)
        return 0;
    if (device_check_owner() || checked(kuCtxDestroy(ctx), "kuCtxDestroy"))
        return -1;
    ctx = NULL;
    stream = NULL;
    module = NULL;
    return 0;
}

int device_mem_info(size_t *free_bytes, size_t *total_bytes)
{
    if (device_check_owner())
        return -1;
    return checked(kuMemGetInfo(free_bytes, total_bytes), "kuMemGetInfo");
}

int device_alloc(size_t bytes, torch_dptr *out)
{
    if (device_check_owner())
        return -1;
    return checked(kuMemAlloc(out, bytes ? bytes : 1), "kuMemAlloc");
}

int device_free(torch_dptr ptr)
{
    if (device_check_owner())
        return -1;
    return ptr ? checked(kuMemFree(ptr), "kuMemFree") : 0;
}

int device_h2d(torch_dptr dst, const void *src, size_t bytes)
{
    if (device_check_owner())
        return -1;
    return bytes ? checked(kuMemcpyHtoD(dst, src, bytes), "kuMemcpyHtoD") : 0;
}

int device_d2h(void *dst, torch_dptr src, size_t bytes)
{
    if (device_check_owner())
        return -1;
    return bytes ? checked(kuMemcpyDtoH(dst, src, bytes), "kuMemcpyDtoH") : 0;
}

int device_d2d(torch_dptr dst, torch_dptr src, size_t bytes)
{
    if (device_check_owner())
        return -1;
    return bytes ? checked(kuMemcpyDtoD(dst, src, bytes), "kuMemcpyDtoD") : 0;
}

int device_zero(torch_dptr dst, size_t bytes)
{
    if (device_check_owner())
        return -1;
    return bytes ? checked(kuMemsetD8(dst, 0, bytes), "kuMemsetD8") : 0;
}

int device_lookup(const char *name, torch_kernel *out)
{
    CUfunction fn;
    if (device_check_owner())
        return -1;
    if (!name || !out)
        return checked(KUDA_ERROR_INVALID_VALUE, "device_lookup");
    if (checked(kuModuleGetFunction(&fn, module, name), name))
        return -1;
    *out = (torch_kernel)fn;
    return 0;
}

int device_sync(void)
{
    if (device_check_owner())
        return -1;
    return checked(kuStreamSynchronize(stream), "kuStreamSynchronize");
}

int device_launch(torch_kernel fn, unsigned grid, unsigned block,
                  void **params, float *elapsed_ms)
{
    CUevent start = NULL, end = NULL;
    int rc = -1;
    if (device_check_owner())
        return -1;
    if (elapsed_ms) {
        if (checked(kuEventCreate(&start, KU_EVENT_DEFAULT), "kuEventCreate(start)") ||
            checked(kuEventCreate(&end, KU_EVENT_DEFAULT), "kuEventCreate(end)") ||
            checked(kuEventRecord(start, stream), "kuEventRecord(start)"))
            goto done;
    }
    if (checked(kuLaunchKernel((CUfunction)fn, grid, 1, 1, block, 1, 1,
                               0, stream, params, NULL), "kuLaunchKernel"))
        goto done;
    if (elapsed_ms && checked(kuEventRecord(end, stream), "kuEventRecord(end)")) {
        kuStreamSynchronize(stream); /* Drain the submitted kernel on timing failure. */
        goto done;
    }
    if (checked(kuStreamSynchronize(stream), "kuStreamSynchronize"))
        goto done;
    if (elapsed_ms && checked(kuEventElapsedTime(elapsed_ms, start, end),
                              "kuEventElapsedTime"))
        goto done;
    rc = 0;
done:
    if (end)
        kuEventDestroy(end);
    if (start)
        kuEventDestroy(start);
    return rc;
}
