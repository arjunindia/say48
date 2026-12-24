/* CPython binding for the native SpeechSR-48k engine (native/src/sr.c). */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <limits.h>
#include <string.h>

#include "sr.h"

typedef struct {
    PyObject_HEAD sr_model *model;
} ModelObject;

static PyTypeObject ModelType;

static int check_open(ModelObject *self) {
    if (!self->model) {
        PyErr_SetString(PyExc_RuntimeError, "SpeechSR model is closed");
        return -1;
    }
    return 0;
}

static int buffer_as_f32(PyObject *obj, Py_buffer *view, int writable) {
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, view, flags) < 0) return -1;
    if (view->ndim != 1 || view->itemsize != (Py_ssize_t)sizeof(float)) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_ValueError, "expected a 1-D float32 buffer");
        return -1;
    }
    if (view->format && strcmp(view->format, "f") != 0 && strcmp(view->format, "@f") != 0 &&
        strcmp(view->format, "=f") != 0 && strcmp(view->format, "<f") != 0) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_TypeError, "expected float32 ('f') data");
        return -1;
    }
    return 0;
}

static int Model_init(ModelObject *self, PyObject *args, PyObject *kwargs) {
    const char *weights_bin = NULL;
    const char *weights_txt = NULL;
    static char *kwlist[] = {"weights_bin", "weights_txt", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "ss:NativeModel", kwlist, &weights_bin,
                                     &weights_txt)) {
        return -1;
    }
    if (self->model) {
        PyErr_SetString(PyExc_RuntimeError, "model already initialized");
        return -1;
    }
    Py_BEGIN_ALLOW_THREADS
    self->model = sr_load(weights_bin, weights_txt);
    Py_END_ALLOW_THREADS
    if (!self->model) {
        PyErr_SetString(PyExc_RuntimeError, "failed to load SpeechSR weights");
        return -1;
    }
    return 0;
}

static void Model_dealloc(ModelObject *self) {
    if (self->model) sr_free(self->model);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *Model_close(ModelObject *self, PyObject *Py_UNUSED(ignored)) {
    if (self->model) {
        sr_free(self->model);
        self->model = NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *Model_set_window(ModelObject *self, PyObject *args) {
    int core, ctx;
    if (!PyArg_ParseTuple(args, "ii:set_window", &core, &ctx)) return NULL;
    if (check_open(self) < 0) return NULL;
    sr_set_window(self->model, core, ctx);
    Py_RETURN_NONE;
}

static PyObject *Model_set_threads(ModelObject *self, PyObject *arg) {
    long n = PyLong_AsLong(arg);
    if (n == -1 && PyErr_Occurred()) return NULL;
    if (check_open(self) < 0) return NULL;
    sr_set_threads((int)n);
    Py_RETURN_NONE;
}

static PyObject *Model_forward_into(ModelObject *self, PyObject *args) {
    PyObject *in_obj, *out_obj;
    if (!PyArg_ParseTuple(args, "OO:forward_into", &in_obj, &out_obj)) return NULL;
    if (check_open(self) < 0) return NULL;

    Py_buffer inb, outb;
    if (buffer_as_f32(in_obj, &inb, 0) < 0) return NULL;
    if (buffer_as_f32(out_obj, &outb, 1) < 0) {
        PyBuffer_Release(&inb);
        return NULL;
    }

    Py_ssize_t n = inb.len / (Py_ssize_t)sizeof(float);
    if (n > INT_MAX / 3) {
        PyBuffer_Release(&inb);
        PyBuffer_Release(&outb);
        PyErr_SetString(PyExc_OverflowError, "input too large");
        return NULL;
    }
    if (outb.len < 3 * n * (Py_ssize_t)sizeof(float)) {
        PyBuffer_Release(&inb);
        PyBuffer_Release(&outb);
        PyErr_SetString(PyExc_ValueError, "output buffer must hold 3x the input samples");
        return NULL;
    }

    sr_model *model = self->model;
    const float *in = (const float *)inb.buf;
    float *out = (float *)outb.buf;
    Py_BEGIN_ALLOW_THREADS
    sr_forward(model, in, (int)n, out);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&inb);
    PyBuffer_Release(&outb);
    Py_RETURN_NONE;
}

static PyObject *Model_forward(ModelObject *self, PyObject *arg) {
    if (check_open(self) < 0) return NULL;

    Py_buffer inb;
    if (buffer_as_f32(arg, &inb, 0) < 0) return NULL;
    Py_ssize_t n = inb.len / (Py_ssize_t)sizeof(float);
    if (n > INT_MAX / 3) {
        PyBuffer_Release(&inb);
        PyErr_SetString(PyExc_OverflowError, "input too large");
        return NULL;
    }

    PyObject *out_obj = PyByteArray_FromStringAndSize(NULL, 3 * n * (Py_ssize_t)sizeof(float));
    if (!out_obj) {
        PyBuffer_Release(&inb);
        return NULL;
    }
    Py_buffer outb;
    if (PyObject_GetBuffer(out_obj, &outb, PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&inb);
        Py_DECREF(out_obj);
        return NULL;
    }

    sr_model *model = self->model;
    const float *in = (const float *)inb.buf;
    float *out = (float *)outb.buf;
    Py_BEGIN_ALLOW_THREADS
    sr_forward(model, in, (int)n, out);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&outb);
    PyBuffer_Release(&inb);
    return out_obj;
}

static PyMethodDef Model_methods[] = {
    {"close", (PyCFunction)Model_close, METH_NOARGS, "Free the native model."},
    {"set_window", (PyCFunction)Model_set_window, METH_VARARGS,
     "set_window(core, ctx): samples per window and context per side (0 = whole input)."},
    {"set_threads", (PyCFunction)Model_set_threads, METH_O,
     "set_threads(n): OpenMP thread count (<=0 leaves the default)."},
    {"forward_into", (PyCFunction)Model_forward_into, METH_VARARGS,
     "forward_into(input, output): write 3*len(input) float32 samples into output."},
    {"forward", (PyCFunction)Model_forward, METH_O,
     "forward(input) -> bytearray: super-resolved float32 samples."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject ModelType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "say48._sr.NativeModel",
    .tp_basicsize = sizeof(ModelObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Native SpeechSR-48k model.",
    .tp_methods = Model_methods,
    .tp_init = (initproc)Model_init,
    .tp_new = PyType_GenericNew,
    .tp_dealloc = (destructor)Model_dealloc,
};

static struct PyModuleDef moduledef = {PyModuleDef_HEAD_INIT, "say48._sr", NULL, -1, NULL};

PyMODINIT_FUNC PyInit__sr(void) {
    if (PyType_Ready(&ModelType) < 0) return NULL;
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    Py_INCREF(&ModelType);
    if (PyModule_AddObject(m, "NativeModel", (PyObject *)&ModelType) < 0) {
        Py_DECREF(&ModelType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
