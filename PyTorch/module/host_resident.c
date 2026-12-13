/* Private arena I/O and resident module ABI for the host model runner. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "device_backend.h"
#include "device_memory.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#ifdef TORCH_NATIVE_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

static PyObject *fail(void)
{
    PyErr_SetString(PyExc_RuntimeError, torch_last_error());
    return NULL;
}

static PyObject *range_push(PyObject *self, PyObject *value)
{
    const char *name = PyUnicode_AsUTF8(value);
    if (!name)
        return NULL;
#ifdef TORCH_NATIVE_NVTX
    nvtxRangePushA(name);
#endif
    Py_RETURN_NONE;
}

static PyObject *range_pop(PyObject *self, PyObject *unused)
{
#ifdef TORCH_NATIVE_NVTX
    nvtxRangePop();
#endif
    Py_RETURN_NONE;
}

static PyObject *allocate(PyObject *self, PyObject *args)
{
    Py_ssize_t bytes;
    int category;
    if (!PyArg_ParseTuple(args, "ni", &bytes, &category))
        return NULL;
    if (bytes <= 0) {
        PyErr_SetString(PyExc_ValueError, "expected positive allocation size");
        return NULL;
    }
    torch_arena *arena = torch_arena_current();
    torch_allocation id;
    if (torch_arena_alloc(arena, (size_t)bytes, (torch_mem_category)category, &id))
        return fail();
    PyObject *result = PyLong_FromUnsignedLongLong(id);
    if (!result)
        torch_arena_free(arena, id);
    return result;
}

static PyObject *release(PyObject *self, PyObject *value)
{
    torch_allocation id = PyLong_AsUnsignedLongLong(value);
    if (PyErr_Occurred())
        return NULL;
    if (torch_arena_free(torch_arena_current(), id))
        return fail();
    Py_RETURN_NONE;
}

static PyObject *offset_of(PyObject *self, PyObject *value)
{
    torch_allocation id = PyLong_AsUnsignedLongLong(value);
    if (PyErr_Occurred())
        return NULL;
    size_t offset, payload, aligned;
    int category;
    if (torch_arena_offset(torch_arena_current(), id, &offset, &payload, &aligned, &category))
        return fail();
    return Py_BuildValue("{s:K,s:K,s:K,s:i}", "offset_bytes", (unsigned long long)offset,
                         "payload_bytes", (unsigned long long)payload,
                         "aligned_bytes", (unsigned long long)aligned, "category", category);
}

typedef struct {
    torch_allocation id;
    size_t offset, bytes;
} span;

static int parse_span(PyObject *value, span *result)
{
    if (!PyTuple_Check(value) || PyTuple_GET_SIZE(value) != 3) {
        PyErr_SetString(PyExc_TypeError, "expected allocation ID, byte offset and byte count");
        return -1;
    }
    result->id = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(value, 0));
    if (PyErr_Occurred())
        return -1;
    result->offset = PyLong_AsSize_t(PyTuple_GET_ITEM(value, 1));
    if (PyErr_Occurred())
        return -1;
    result->bytes = PyLong_AsSize_t(PyTuple_GET_ITEM(value, 2));
    if (PyErr_Occurred())
        return -1;
    return 0;
}

static PyObject *upload(PyObject *self, PyObject *args)
{
    PyObject *span_arg, *value;
    if (!PyArg_ParseTuple(args, "OO", &span_arg, &value))
        return NULL;
    span dest;
    if (parse_span(span_arg, &dest))
        return NULL;
    Py_buffer buf;
    if (PyObject_GetBuffer(value, &buf, PyBUF_SIMPLE) != 0)
        return NULL;
    if ((size_t)buf.len != dest.bytes) {
        PyBuffer_Release(&buf);
        PyErr_SetString(PyExc_ValueError, "upload size differs from view size");
        return NULL;
    }
    int rc = torch_arena_h2d(torch_arena_current(), dest.id, dest.offset, buf.buf, dest.bytes);
    PyBuffer_Release(&buf);
    if (rc)
        return fail();
    Py_RETURN_NONE;
}

static PyObject *download(PyObject *self, PyObject *value)
{
    span src;
    if (parse_span(value, &src))
        return NULL;
    torch_arena *arena = torch_arena_current();
    torch_dptr ignored;
    if (torch_arena_pointer(arena, src.id, src.offset, src.bytes, &ignored))
        return fail();
    if (src.bytes > PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_OverflowError, "download exceeds Python byte storage");
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)src.bytes);
    if (!out)
        return NULL;
    if (torch_arena_d2h(arena, PyBytes_AS_STRING(out), src.id, src.offset, src.bytes)) {
        Py_DECREF(out);
        return fail();
    }
    return out;
}

static PyObject *copy_device(PyObject *self, PyObject *args)
{
    PyObject *d, *s;
    if (!PyArg_ParseTuple(args, "OO", &d, &s))
        return NULL;
    span dst, src;
    if (parse_span(d, &dst) || parse_span(s, &src))
        return NULL;
    if (src.bytes != dst.bytes) {
        PyErr_SetString(PyExc_ValueError, "device copy requires equal view sizes");
        return NULL;
    }
    if (torch_arena_d2d(torch_arena_current(), dst.id, dst.offset, src.id, src.offset, src.bytes))
        return fail();
    Py_RETURN_NONE;
}

static PyObject *zero(PyObject *self, PyObject *value)
{
    span dst;
    if (parse_span(value, &dst))
        return NULL;
    if (torch_arena_zero(torch_arena_current(), dst.id, dst.offset, dst.bytes))
        return fail();
    Py_RETURN_NONE;
}

typedef struct {
    const char *name, *abi;
    int block;
} resident_signature;

static const resident_signature kernels[] = {
    {"vec_add", "pppi", 256},
    {"resident_gather", "pppii", 128},
    {"resident_linear", "ppPpiii", 256},
    {"resident_rms", "pppif", 128},
    {"resident_rope", "ppppiiii", 128},
    {"resident_append", "pppppii", 128},
    {"resident_attention", "pppppppiiiiif", 128},
    {"resident_swiglu", "ppi", 128},
    {"resident_greedy", "ppi", 128},
    {NULL, NULL, 0}
};

typedef union {
    torch_dptr pointer;
    int integer;
    float scalar;
} argument;

static unsigned blocks_for(uint64_t work, unsigned threads)
{
    return (unsigned)((work + threads - 1) / threads);
}

static int contains(const span *buffer, uint64_t elements)
{
    return elements && elements <= buffer->bytes / 4;
}

static int dimensions_ok(size_t operation, unsigned grid, const argument *a, const span *s)
{
    /* Bounding scalar dimensions also keeps every device-side int product
     * within range. Row counts in the model are further capped by its plan. */
#define N(i) ((uint64_t)a[(i)].integer)
#define POS(i, maximum) (a[(i)].integer > 0 && N(i) <= (maximum))
    const uint64_t dim = 1u << 20, rows = 132;
    switch (operation) {
    case 0: /* vec_add */
        return POS(3, INT_MAX - 255) && grid == blocks_for(N(3), 256) &&
            contains(s, N(3)) && contains(s + 1, N(3)) && contains(s + 2, N(3));
    case 1: /* gather */
        return POS(3, rows) && POS(4, dim) && grid == blocks_for(N(3) * N(4), 128) &&
            contains(s, N(4)) && contains(s + 1, N(3)) && contains(s + 2, N(3) * N(4));
    case 2: /* linear */
        return POS(4, rows) && POS(5, dim) && POS(6, dim) &&
            grid == (N(4) <= 4 ? blocks_for(N(4) * N(5), 8)
                              : blocks_for(N(4), 16) * blocks_for(N(5), 64)) &&
            contains(s, N(4) * N(6)) && contains(s + 1, N(5) * N(6)) &&
            (!a[2].pointer || contains(s + 2, N(5))) && contains(s + 3, N(4) * N(5));
    case 3: /* rms */
        return grid <= rows && POS(3, dim) && a[4].scalar > 0 &&
            contains(s, grid * N(3)) && contains(s + 1, N(3)) && contains(s + 2, grid * N(3));
    case 4: /* rope */
        return POS(4, rows) && POS(5, 1024) && POS(6, 1024) && N(6) % 2 == 0 &&
            N(7) <= 1 && grid == blocks_for(N(4) * N(5) * (N(6) / 2), 128) &&
            contains(s, N(4) * N(5) * N(6)) &&
            contains(s + 1, N(6) / 2) && contains(s + 2, N(6) / 2) && contains(s + 3, N(4));
    case 5: /* paged append */
        return POS(5, rows) && POS(6, dim) && grid == blocks_for(N(5) * N(6), 128) &&
            contains(s, N(6)) && contains(s + 1, N(6)) &&
            contains(s + 2, N(5) * N(6)) && contains(s + 3, N(5) * N(6)) && contains(s + 4, N(5));
    case 6: /* paged attention */
        return POS(7, 1024) && POS(8, 1024) && N(7) % N(8) == 0 && POS(9, 1024) &&
            N(10) == 16 && POS(11, 128) && a[12].scalar > 0 && grid % N(7) == 0 &&
            grid / N(7) <= rows && contains(s, grid * N(9)) &&
            contains(s + 1, N(10) * N(8) * N(9)) && contains(s + 2, N(10) * N(8) * N(9)) &&
            contains(s + 3, grid / N(7)) && contains(s + 4, grid / N(7)) &&
            contains(s + 5, N(11)) && contains(s + 6, grid * N(9));
    case 7: /* SwiGLU */
        return POS(2, INT_MAX - 127) && grid == blocks_for(N(2), 128) &&
            contains(s, N(2)) && contains(s + 1, N(2));
    case 8: /* greedy */
        return grid <= 4 && POS(2, dim) && contains(s, grid * N(2)) && contains(s + 1, grid);
    default:
        return 0;
    }
#undef POS
#undef N
}

/* The runner validates the tensor shapes, indices and logical read/write
 * ranges before entering this private ABI. Verify every arena view and
 * argument type again before extracting pointers for the device launch. */
static PyObject *launch(PyObject *self, PyObject *args)
{
    const char *name;
    int grid;
    PyObject *params;
    if (!PyArg_ParseTuple(args, "siO!", &name, &grid, &PyTuple_Type, &params))
        return NULL;
    const resident_signature *kernel = kernels;
    while (kernel->name && strcmp(kernel->name, name))
        ++kernel;
    if (!kernel->name || grid <= 0 || strlen(kernel->abi) != (size_t)PyTuple_GET_SIZE(params)) {
        PyErr_SetString(PyExc_ValueError, "invalid resident kernel or argument list");
        return NULL;
    }

    torch_arena *arena = torch_arena_current();
    void *argv[13];
    argument values[13];
    span views[13] = {{0}};
    for (size_t i = 0; kernel->abi[i]; ++i) {
        PyObject *item = PyTuple_GET_ITEM(params, (Py_ssize_t)i);
        char type = kernel->abi[i];
        if (type == 'i') {
            long value = PyLong_AsLong(item);
            if (PyErr_Occurred())
                return NULL;
            if (value < INT_MIN || value > INT_MAX) {
                PyErr_SetString(PyExc_OverflowError, "kernel integer is outside int32");
                return NULL;
            }
            values[i].integer = (int)value;
        } else if (type == 'f') {
            double value = PyFloat_AsDouble(item);
            if (PyErr_Occurred())
                return NULL;
            if (!(value >= -FLT_MAX && value <= FLT_MAX)) {
                PyErr_SetString(PyExc_ValueError, "kernel scalar is outside finite float32");
                return NULL;
            }
            values[i].scalar = (float)value;
        } else if (type == 'P' && item == Py_None) {
            values[i].pointer = 0;
        } else {
            span *arg = &views[i];
            if (parse_span(item, arg))
                return NULL;
            if (arg->offset % sizeof(float) || !arg->bytes || arg->bytes % sizeof(float)) {
                PyErr_SetString(PyExc_ValueError, "kernel view must be nonempty and 4-byte aligned");
                return NULL;
            }
            if (torch_arena_pointer(arena, arg->id, arg->offset, arg->bytes, &values[i].pointer))
                return fail();
        }
        argv[i] = &values[i];
    }

    if (!dimensions_ok((size_t)(kernel - kernels), (unsigned)grid, values, views)) {
        PyErr_SetString(PyExc_ValueError, "resident kernel dimensions exceed a supplied arena view or launch bound");
        return NULL;
    }
    float elapsed;
    if (torch_backend_launch(kernel->name, grid, kernel->block, argv, &elapsed))
        return fail();
    return PyFloat_FromDouble(elapsed);
}

PyMethodDef torch_resident_methods[] = {
    {"_arena_alloc", allocate, METH_VARARGS, NULL},
    {"_arena_free", release, METH_O, NULL},
    {"_arena_offset", offset_of, METH_O, NULL},
    {"_arena_upload", upload, METH_VARARGS, NULL},
    {"_arena_download", download, METH_O, NULL},
    {"_arena_copy", copy_device, METH_VARARGS, NULL},
    {"_arena_zero", zero, METH_O, NULL},
    {"_arena_launch", launch, METH_VARARGS, NULL},
    {"_nvtx_push", range_push, METH_O, NULL},
    {"_nvtx_pop", range_pop, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};
