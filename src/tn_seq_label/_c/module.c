/* Python interface of the kernels: tn_seq_label._ckernels.

   Arrays are read and written through the buffer protocol, so NumPy is not
   needed to compile. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "kernels.h"

/* Get a C-contiguous array with the given item type ('d' or '?') and shape.
   A negative size accepts any size and is replaced by the actual one. */
static int get_array(PyObject *object, Py_buffer *view, const char *name,
                     char type, int writable, int ndim, Py_ssize_t *shape)
{
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(object, view, flags) < 0)
        return -1;
    int valid = view->ndim == ndim && view->format
                && view->format[0] == type && view->format[1] == '\0';
    for (int k = 0; valid && k < ndim; k++) {
        if (shape[k] < 0)
            shape[k] = view->shape[k];
        valid = view->shape[k] == shape[k];
    }
    if (!valid) {
        PyErr_Format(PyExc_ValueError, "%s has a wrong shape or type", name);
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

PyDoc_STRVAR(forward_backward_doc,
"forward_backward(emis, trans, start, end, mask, log_z, node, edge)\n--\n\n"
"Write log_z, node, and edge. Arrays are float64; mask is bool or None.");

static PyObject *forward_backward(PyObject *self, PyObject *args)
{
    PyObject *emis, *trans, *start, *end, *mask, *log_z, *node, *edge;
    if (!PyArg_ParseTuple(args, "OOOOOOOO:forward_backward", &emis, &trans, &start,
                          &end, &mask, &log_z, &node, &edge))
        return NULL;

    Py_buffer v[8];
    int count = 0, status = -1;
    Py_ssize_t steps[3] = {-1, -1, -1};
    if (get_array(emis, &v[count], "emis", 'd', 0, 3, steps) < 0)
        goto done;
    count++;
    const Py_ssize_t N = steps[0], T = steps[1], L = steps[2];
    if (T == 0 || L == 0) {
        PyErr_SetString(PyExc_ValueError, "emis needs at least one step and one label");
        goto done;
    }
    Py_ssize_t batch[1] = {N}, label[1] = {L}, pairs[2] = {L, L}, edges[3] = {N, L, L};
    if (get_array(trans, &v[count], "trans", 'd', 0, 2, pairs) < 0)
        goto done;
    count++;
    if (get_array(start, &v[count], "start", 'd', 0, 1, label) < 0)
        goto done;
    count++;
    if (get_array(end, &v[count], "end", 'd', 0, 1, label) < 0)
        goto done;
    count++;
    if (get_array(log_z, &v[count], "log_z", 'd', 1, 1, batch) < 0)
        goto done;
    count++;
    if (get_array(node, &v[count], "node", 'd', 1, 3, steps) < 0)
        goto done;
    count++;
    if (get_array(edge, &v[count], "edge", 'd', 1, 3, edges) < 0)
        goto done;
    count++;
    const unsigned char *allowed = NULL;
    if (mask != Py_None) {
        if (get_array(mask, &v[count], "mask", '?', 0, 3, steps) < 0)
            goto done;
        allowed = v[count].buf;
        count++;
    }

    Py_BEGIN_ALLOW_THREADS
    status = tn_forward_backward(v[0].buf, v[1].buf, v[2].buf, v[3].buf, allowed, N, T,
                                 L, v[4].buf, v[5].buf, v[6].buf);
    Py_END_ALLOW_THREADS
    if (status < 0)
        PyErr_NoMemory();
done:
    release(v, count);
    if (status < 0)
        return NULL;
    Py_RETURN_NONE;
}

PyDoc_STRVAR(viterbi_doc,
"viterbi(emis, trans, start, end, log_floor)\n--\n\n"
"Return (path, score). Arrays are float64; log_floor is a float or None.");

static PyObject *viterbi(PyObject *self, PyObject *args)
{
    PyObject *emis, *trans, *start, *end, *log_floor, *labels = NULL, *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOO:viterbi", &emis, &trans, &start, &end, &log_floor))
        return NULL;
    double floor = 0.0, score = 0.0;
    if (log_floor != Py_None) {
        floor = PyFloat_AsDouble(log_floor);
        if (floor == -1.0 && PyErr_Occurred())
            return NULL;
    }

    Py_buffer v[4];
    int count = 0, status;
    ptrdiff_t *path = NULL;
    Py_ssize_t steps[2] = {-1, -1};
    if (get_array(emis, &v[count], "emis", 'd', 0, 2, steps) < 0)
        goto done;
    count++;
    const Py_ssize_t T = steps[0], L = steps[1];
    if (T == 0 || L == 0) {
        PyErr_SetString(PyExc_ValueError, "emis needs at least one step and one label");
        goto done;
    }
    Py_ssize_t label[1] = {L}, pairs[2] = {L, L};
    if (get_array(trans, &v[count], "trans", 'd', 0, 2, pairs) < 0)
        goto done;
    count++;
    if (get_array(start, &v[count], "start", 'd', 0, 1, label) < 0)
        goto done;
    count++;
    if (get_array(end, &v[count], "end", 'd', 0, 1, label) < 0)
        goto done;
    count++;
    path = PyMem_New(ptrdiff_t, T);
    if (!path) {
        PyErr_NoMemory();
        goto done;
    }

    Py_BEGIN_ALLOW_THREADS
    status = tn_viterbi(v[0].buf, v[1].buf, v[2].buf, v[3].buf,
                        log_floor == Py_None ? NULL : &floor, T, L, path, &score);
    Py_END_ALLOW_THREADS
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
    release(v, count);
    return result;
}

static PyMethodDef methods[] = {
    {"forward_backward", forward_backward, METH_VARARGS, forward_backward_doc},
    {"viterbi", viterbi, METH_VARARGS, viterbi_doc},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef_Slot slots[] = {
#ifdef Py_mod_gil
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
