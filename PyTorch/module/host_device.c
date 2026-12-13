/* Private diagnostics for the host build. Exercise the same module, stream
 * and launch path as dispatch.c without its compatibility CPU fallback. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "device_backend.h"
#include <limits.h>

static PyObject *failure(void)
{
    PyErr_SetString(PyExc_RuntimeError, torch_last_error());
    return NULL;
}

static PyObject *backend_info(PyObject *self, PyObject *unused)
{
    const torch_device_info *info = torch_backend_info();
    size_t available, total;
    if (!info || device_mem_info(&available, &total) != 0)
        return failure();
#ifdef TORCH_CUDA_MODULE
    const char *image = TORCH_CUDA_MODULE;
#else
    const char *image = NULL; /* compiled into _torch.so */
#endif
    return Py_BuildValue("{s:s,s:s,s:s,s:(ii),s:i,s:i,s:z,s:K,s:K,s:K}",
                         "project_commit", TORCH_SOURCE_REV,
                         "backend", info->backend,
                         "device", info->name,
                         "compute_capability", info->major, info->minor,
                         "driver_api_version", info->driver_version,
                         "toolkit_version", info->toolkit_version,
                         "module", image,
                         "device_free_bytes", (unsigned long long)available,
                         "device_total_bytes", (unsigned long long)total,
                         "completed_launches", torch_backend_launch_count());
}

static PyObject *backend_close(PyObject *self, PyObject *unused)
{
    if (torch_backend_close() != 0)
        return failure();
    Py_RETURN_NONE;
}

/* Input and output are native-endian FP32 byte strings. Seed z with x so a
 * no-op memset can't pass just because fresh device pages contained zeros.
 * Read back the cleared buffer and a D2D copy of the kernel output. */
static PyObject *backend_add(PyObject *self, PyObject *args)
{
    const char *a, *b;
    Py_ssize_t size, other;
    if (!PyArg_ParseTuple(args, "y#y#", &a, &size, &b, &other))
        return NULL;
    if (size != other || !size || size % sizeof(float) ||
        size / sizeof(float) > INT_MAX - 255) {
        PyErr_SetString(PyExc_ValueError, "expected two equal, nonempty FP32 buffers");
        return NULL;
    }
    if (torch_kuda_ready() != 0)
        return failure();
    PyObject *zero = PyBytes_FromStringAndSize(NULL, size);
    PyObject *result = PyBytes_FromStringAndSize(NULL, size);
    if (!zero || !result) {
        Py_XDECREF(zero);
        Py_XDECREF(result);
        return NULL;
    }

    int n = (int)(size / sizeof(float));
    torch_dptr x = 0, y = 0, z = 0;
    float elapsed_ms = 0;
    void *params[] = {&x, &y, &z, &n};
    int failed = torch_kuda_upload(a, size, &x) ||
                 torch_kuda_upload(b, size, &y) ||
                 torch_kuda_alloc(size, &z) ||
                 device_d2d(z, x, size) ||
                 device_zero(z, size) ||
                 device_d2h(PyBytes_AS_STRING(zero), z, size) ||
                 torch_backend_launch("vec_add", (n + 255) / 256, 256, params, &elapsed_ms) ||
                 device_d2d(x, z, size) ||
                 torch_kuda_download(PyBytes_AS_STRING(result), x, size);
    if (device_free(z)) failed = 1;
    if (device_free(y)) failed = 1;
    if (device_free(x)) failed = 1;
    if (failed) {
        Py_DECREF(zero);
        Py_DECREF(result);
        return failure();
    }
    return Py_BuildValue("NNf", zero, result, elapsed_ms);
}

PyMethodDef torch_host_methods[] = {
    {"_backend_info", backend_info, METH_NOARGS, NULL},
    {"_backend_close", backend_close, METH_NOARGS, NULL},
    {"_backend_add", backend_add, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};
