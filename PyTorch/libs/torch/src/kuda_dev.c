/* Shared synchronous dispatch for the host-master tensor path.
 * The build selects exactly one adapter. All device calls stay on its owner. */
#include "device_backend.h"
#include "device_memory.h"
#include <string.h>

static int initialized;
static torch_device_info info;

#define FN_CACHE 16
static struct {
    char name[64];
    torch_kernel fn;
} fn_cache[FN_CACHE];
static int fn_cached;
static unsigned long long launches;

unsigned long long torch_backend_launch_count(void)
{
    return launches;
}

int torch_kuda_ready(void)
{
    if (!initialized) {
        if (device_open(&info) != 0)
            return -1;
        initialized = 1;
        return 0;
    }
    return device_check_owner();
}

const torch_device_info *torch_backend_info(void)
{
    return torch_kuda_ready() == 0 ? &info : NULL;
}

int torch_backend_close(void)
{
    if (!initialized)
        return 0;
    if (torch_arena_current()) {
        torch_set_error("cannot close the backend while its device arena is open");
        return -1;
    }
    if (device_check_owner() != 0)
        return -1;
    int rc = device_close();
    fn_cached = initialized = 0;
    launches = 0;
    return rc;
}

int torch_kuda_available(void)
{
    return torch_kuda_ready() == 0;
}

const char *torch_kuda_device_name(void)
{
    return torch_kuda_ready() == 0 ? info.name : "";
}

int torch_kuda_alloc(size_t bytes, torch_dptr *out)
{
    if (torch_arena_current()) {
        *out = 0;
        torch_set_error("direct allocation disabled while the device arena is open");
        return -1;
    }
    return device_alloc(bytes, out);
}

int torch_kuda_upload(const void *host, size_t bytes, torch_dptr *out)
{
    if (torch_kuda_alloc(bytes, out) != 0)
        return -1;
    if (device_h2d(*out, host, bytes) != 0) {
        device_free(*out);
        *out = 0;
        return -1;
    }
    return 0;
}

int torch_kuda_download(void *host, torch_dptr d, size_t bytes)
{
    return device_d2h(host, d, bytes);
}

void torch_kuda_release(torch_dptr d)
{
    if (d)
        device_free(d);
}

int torch_backend_launch(const char *name, int grid, int block,
                         void **params, float *elapsed_ms)
{
    torch_kernel fn = NULL;
    if (device_check_owner() != 0)
        return -1;
    for (int i = 0; i < fn_cached; i++) {
        if (strcmp(fn_cache[i].name, name) == 0) {
            fn = fn_cache[i].fn;
            break;
        }
    }
    if (!fn) {
        if (device_lookup(name, &fn) != 0)
            return -1;
        if (fn_cached < FN_CACHE && strlen(name) < sizeof(fn_cache[0].name)) {
            strcpy(fn_cache[fn_cached].name, name);
            fn_cache[fn_cached++].fn = fn;
        }
    }
    int rc = device_launch(fn, grid < 1 ? 1 : grid, block, params, elapsed_ms);
    if (rc == 0)
        launches++;
    return rc;
}

int torch_kuda_launch(const char *kernel, int gridx, int blockx, void **params)
{
    return torch_backend_launch(kernel, gridx, blockx, params, NULL);
}
