/* Native host adapter. This object is never linked with libkuda or its SIM. */
#include "device_backend.h"
#include <cuda.h>
#include <pthread.h>
#include <string.h>

#ifdef KUDA_SIM
#error The NVIDIA adapter cannot be built with KUDA_SIM
#endif

static struct {
    pthread_t owner;
    CUcontext context;
    CUmodule module;
    CUevent start, end;
} gpu;

static int fail(CUresult result, const char *what)
{
    const char *message = NULL;
    cuGetErrorString(result, &message);
    torch_set_error("cuda-host: %s: %s (%d)", what,
                    message ? message : "unknown error", (int)result);
    return -1;
}

#define CHECK(call) do { CUresult rc_ = (call); \
    if (rc_ != CUDA_SUCCESS) return fail(rc_, #call); } while (0)

int device_check_owner(void)
{
    if (!gpu.context || !pthread_equal(gpu.owner, pthread_self())) {
        torch_set_error("cuda-host: device call outside the owning thread");
        return -1;
    }
    CUcontext current;
    CHECK(cuCtxGetCurrent(&current));
    if (current != gpu.context) {
        torch_set_error("cuda-host: owner context is not current");
        return -1;
    }
    return 0;
}

/* Attempt all releases, including on partial initialization. Context
 * destruction also restores the caller's previous current context. */
static CUresult teardown(void)
{
    CUresult error = CUDA_SUCCESS;
#define RELEASE(handle, destroy) do { if (handle) { \
    CUresult rc_ = destroy(handle); if (!error) error = rc_; } } while (0)
    RELEASE(gpu.end, cuEventDestroy);
    RELEASE(gpu.start, cuEventDestroy);
    RELEASE(gpu.module, cuModuleUnload);
    RELEASE(gpu.context, cuCtxDestroy);
#undef RELEASE
    memset(&gpu, 0, sizeof(gpu));
    return error;
}

static int setup(torch_device_info *info)
{
    CUdevice dev;
    *info = (torch_device_info){.backend = "cuda-host", .toolkit_version = CUDA_VERSION};
    CHECK(cuInit(0));
    CHECK(cuDriverGetVersion(&info->driver_version));
    CHECK(cuDeviceGet(&dev, 0));
    CHECK(cuDeviceGetName(info->name, sizeof(info->name), dev));
    CHECK(cuDeviceGetAttribute(&info->major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CHECK(cuDeviceGetAttribute(&info->minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    if (info->major != 12 || info->minor != 0) {
        torch_set_error("cuda-host: expected sm_120, got %d.%d on %s",
                        info->major, info->minor, info->name);
        return -1;
    }
    gpu.owner = pthread_self();
    CHECK(cuCtxCreate(&gpu.context, NULL, 0, dev));
    CHECK(cuModuleLoad(&gpu.module, TORCH_CUDA_MODULE));
    /* Use this private context's default stream for copies, launches and
     * events alike. No implicit cross-stream ordering is required. */
    CHECK(cuEventCreate(&gpu.start, CU_EVENT_DEFAULT));
    CHECK(cuEventCreate(&gpu.end, CU_EVENT_DEFAULT));
    return 0;
}

int device_open(torch_device_info *info)
{
    if (gpu.context) {
        torch_set_error("cuda-host: context already open");
        return -1;
    }
    if (setup(info) != 0) {
        teardown();
        return -1;
    }
    return 0;
}

#define REQUIRE_OWNER() do { if (device_check_owner() != 0) return -1; } while (0)

int device_close(void)
{
    REQUIRE_OWNER();
    CHECK(teardown());
    return 0;
}

int device_mem_info(size_t *free_bytes, size_t *total_bytes)
{
    REQUIRE_OWNER();
    CHECK(cuMemGetInfo(free_bytes, total_bytes));
    return 0;
}

int device_alloc(size_t bytes, torch_dptr *out)
{
    CUdeviceptr ptr;
    *out = 0;
    REQUIRE_OWNER();
    CHECK(cuMemAlloc(&ptr, bytes ? bytes : 1));
    *out = (torch_dptr)ptr;
    return 0;
}

int device_free(torch_dptr ptr)
{
    REQUIRE_OWNER();
    if (ptr)
        CHECK(cuMemFree(ptr));
    return 0;
}

/* Pageable H2D can return after staging. D2D and memset may also be
 * asynchronous to the host. Finish default-stream work before returning. */
int device_h2d(torch_dptr dst, const void *src, size_t bytes)
{
    REQUIRE_OWNER();
    if (bytes) {
        CHECK(cuMemcpyHtoD(dst, src, bytes));
        CHECK(cuStreamSynchronize(NULL));
    }
    return 0;
}

int device_d2h(void *dst, torch_dptr src, size_t bytes)
{
    REQUIRE_OWNER();
    if (bytes)
        CHECK(cuMemcpyDtoH(dst, src, bytes));
    return 0;
}

int device_d2d(torch_dptr dst, torch_dptr src, size_t bytes)
{
    REQUIRE_OWNER();
    if (bytes) {
        CHECK(cuMemcpyDtoD(dst, src, bytes));
        CHECK(cuStreamSynchronize(NULL));
    }
    return 0;
}

int device_zero(torch_dptr dst, size_t bytes)
{
    REQUIRE_OWNER();
    if (bytes) {
        CHECK(cuMemsetD8(dst, 0, bytes));
        CHECK(cuStreamSynchronize(NULL));
    }
    return 0;
}

int device_lookup(const char *name, torch_kernel *out)
{
    CUfunction fn;
    REQUIRE_OWNER();
    CUresult rc = cuModuleGetFunction(&fn, gpu.module, name);
    if (rc != CUDA_SUCCESS)
        return fail(rc, name);
    *out = (torch_kernel)fn;
    return 0;
}

int device_sync(void)
{
    REQUIRE_OWNER();
    CHECK(cuStreamSynchronize(NULL));
    return 0;
}

int device_launch(torch_kernel fn, unsigned grid, unsigned block,
                  void **params, float *elapsed_ms)
{
    REQUIRE_OWNER();
    if (elapsed_ms)
        CHECK(cuEventRecord(gpu.start, NULL));
    CHECK(cuLaunchKernel((CUfunction)fn, grid, 1, 1, block, 1, 1,
                         0, NULL, params, NULL));
    if (elapsed_ms) {
        CUresult rc = cuEventRecord(gpu.end, NULL);
        if (rc != CUDA_SUCCESS) {
            cuStreamSynchronize(NULL);
            return fail(rc, "cuEventRecord(end)");
        }
    }
    if (device_sync() != 0)
        return -1;
    if (elapsed_ms)
        CHECK(cuEventElapsedTime(elapsed_ms, gpu.start, gpu.end));
    return 0;
}
