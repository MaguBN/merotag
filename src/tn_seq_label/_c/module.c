/* Python interface of the kernels: tn_seq_label._ckernels.

   Arrays are read and written through the buffer protocol, so NumPy is not
   needed to compile. This file checks the shape, type, alignment, and overlap of
   the arrays, as kernels.h requires. The kernels run without the GIL: the buffers
   keep the memory alive, but other threads must not write to the arrays. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "kernels.h"

/* Shapes are written with these letters: sequences, steps, and labels. */
static const char DIMENSIONS[] = "NTL";

typedef struct {
    const char *name;
    char type; /* 'd' (double) or '?' (bool) */
    int writable;
    const char *shape;
} Array;

/* The offset of x is the alignment of double: 4 on some 32-bit systems. */
struct double_alignment {
    char c;
    double x;
};

/* Get a contiguous and aligned array. A negative size in sizes accepts any value
   and is replaced by the actual one. */
static int get_array(PyObject *object, const Array *array, Py_ssize_t *sizes,
                     Py_buffer *view)
{
    const int flags =
        PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (array->writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(object, view, flags) < 0)
        return -1;
    const int is_double = array->type == 'd';
    const size_t itemsize = is_double ? sizeof(double) : 1;
    const size_t alignment = is_double ? offsetof(struct double_alignment, x) : 1;
    const int ndim = (int)strlen(array->shape);
    int valid = view->ndim == ndim && view->format && view->format[0] == array->type
                && view->format[1] == '\0' && view->itemsize == (Py_ssize_t)itemsize
                && (uintptr_t)view->buf % alignment == 0;
    for (int k = 0; valid && k < ndim; k++) {
        Py_ssize_t *size = &sizes[strchr(DIMENSIONS, array->shape[k]) - DIMENSIONS];
        if (*size < 0)
            *size = view->shape[k];
        valid = view->shape[k] == *size;
    }
    if (!valid) {
        PyErr_Format(PyExc_ValueError, "%s has a wrong shape, type or alignment",
                     array->name);
        PyBuffer_Release(view);
        return -1;
    }
    return 0;
}

static void release(Py_buffer *views, int count)
{
    for (int k = 0; k < count; k++)
        PyBuffer_Release(&views[k]);
}

static int overlap(const Py_buffer *a, const Py_buffer *b)
{
    const uintptr_t x = (uintptr_t)a->buf, y = (uintptr_t)b->buf;
    if (a->len == 0 || b->len == 0)
        return 0;
    return x < y ? y - x < (size_t)a->len : x - y < (size_t)b->len;
}

/* Get count arrays and check them together. On error no view is kept. */
static int get_arrays(PyObject **objects, const Array *arrays, int count,
                      Py_ssize_t *sizes, Py_buffer *views)
{
    for (int k = 0; k < count; k++) {
        if (get_array(objects[k], &arrays[k], sizes, &views[k]) < 0) {
            release(views, k);
            return -1;
        }
    }
    for (int k = 0; k < count; k++) {
        for (int m = 0; arrays[k].writable && m < count; m++) {
            if (m != k && overlap(&views[k], &views[m])) {
                PyErr_Format(PyExc_ValueError, "%s overlaps %s", arrays[k].name,
                             arrays[m].name);
                release(views, count);
                return -1;
            }
        }
    }
    if (sizes[1] == 0 || sizes[2] == 0) {
        PyErr_SetString(PyExc_ValueError, "emis needs at least one step and one label");
        release(views, count);
        return -1;
    }
    return 0;
}

PyDoc_STRVAR(forward_backward_doc,
"forward_backward(emis, trans, start, end, log_z, node, edge, mask)\n--\n\n"
"Write log_z, node, and edge. Arrays are float64; mask is bool or None.");

static PyObject *forward_backward(PyObject *self, PyObject *args)
{
    static const Array arrays[8] = {
        {"emis", 'd', 0, "NTL"}, {"trans", 'd', 0, "LL"}, {"start", 'd', 0, "L"},
        {"end", 'd', 0, "L"},    {"log_z", 'd', 1, "N"},  {"node", 'd', 1, "NTL"},
        {"edge", 'd', 1, "NLL"}, {"mask", '?', 0, "NTL"},
    };
    PyObject *o[8];
    if (!PyArg_ParseTuple(args, "OOOOOOOO:forward_backward", &o[0], &o[1], &o[2], &o[3],
                          &o[4], &o[5], &o[6], &o[7]))
        return NULL;
    const int count = o[7] == Py_None ? 7 : 8;
    Py_ssize_t sizes[3] = {-1, -1, -1};
    Py_buffer v[8];
    if (get_arrays(o, arrays, count, sizes, v) < 0)
        return NULL;

    int status;
    Py_BEGIN_ALLOW_THREADS
    status = tn_forward_backward(v[0].buf, v[1].buf, v[2].buf, v[3].buf,
                                 count == 8 ? v[7].buf : NULL, sizes[0], sizes[1],
                                 sizes[2], v[4].buf, v[5].buf, v[6].buf);
    Py_END_ALLOW_THREADS
    release(v, count);
    if (status < 0)
        return PyErr_NoMemory();
    Py_RETURN_NONE;
}

PyDoc_STRVAR(viterbi_doc,
"viterbi(emis, trans, start, end, log_floor)\n--\n\n"
"Return (path, score). Arrays are float64; log_floor is a float or None.");

static PyObject *viterbi(PyObject *self, PyObject *args)
{
    static const Array arrays[4] = {
        {"emis", 'd', 0, "TL"}, {"trans", 'd', 0, "LL"},
        {"start", 'd', 0, "L"}, {"end", 'd', 0, "L"},
    };
    PyObject *o[4], *log_floor, *labels = NULL, *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOO:viterbi", &o[0], &o[1], &o[2], &o[3], &log_floor))
        return NULL;
    double floor = 0.0, score = 0.0;
    if (log_floor != Py_None) {
        floor = PyFloat_AsDouble(log_floor);
        if (floor == -1.0 && PyErr_Occurred())
            return NULL;
        if (!(floor <= 0.0)) {
            PyErr_SetString(PyExc_ValueError, "log_floor must be at most 0");
            return NULL;
        }
    }
    Py_ssize_t sizes[3] = {-1, -1, -1};
    Py_buffer v[4];
    if (get_arrays(o, arrays, 4, sizes, v) < 0)
        return NULL;

    const Py_ssize_t T = sizes[1], L = sizes[2];
    ptrdiff_t *path = PyMem_New(ptrdiff_t, T);
    if (!path) {
        PyErr_NoMemory();
        goto done;
    }
    int valid = 1, status = 0;
    Py_BEGIN_ALLOW_THREADS
    for (int a = 0; a < 4; a++) {
        const double *x = v[a].buf;
        const Py_ssize_t n = v[a].len / v[a].itemsize;
        for (Py_ssize_t k = 0; k < n; k++)
            valid &= x[k] < INFINITY; /* false for NaN */
    }
    if (valid)
        status = tn_viterbi(v[0].buf, v[1].buf, v[2].buf, v[3].buf,
                            log_floor == Py_None ? NULL : &floor, T, L, path, &score);
    Py_END_ALLOW_THREADS
    if (!valid) {
        PyErr_SetString(PyExc_ValueError, "scores must not be NaN or +inf");
        goto done;
    }
    if (status < 0) {
        PyErr_NoMemory();
        goto done;
    }
    labels = PyList_New(T);
    if (!labels)
        goto done;
    for (Py_ssize_t t = 0; t < T; t++) {
        PyObject *item = PyLong_FromSsize_t(path[t]);
        if (!item)
            goto done;
        PyList_SET_ITEM(labels, t, item);
    }
    result = Py_BuildValue("Od", labels, score);
done:
    Py_XDECREF(labels);
    PyMem_Free(path);
    release(v, 4);
    return result;
}

static PyMethodDef methods[] = {
    {"forward_backward", forward_backward, METH_VARARGS, forward_backward_doc},
    {"viterbi", viterbi, METH_VARARGS, viterbi_doc},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef_Slot slots[] = {
#ifdef Py_mod_gil
    /* No global or module state, and every call has its own memory */
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "tn_seq_label._ckernels",
    .m_doc = "Forward-backward and Viterbi in C.",
    .m_methods = methods,
    .m_slots = slots,
};

PyMODINIT_FUNC PyInit__ckernels(void)
{
    return PyModuleDef_Init(&module);
}
