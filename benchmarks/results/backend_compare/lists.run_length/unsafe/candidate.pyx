# cython: boundscheck=False, wraparound=False, language_level=3
from cpython.list cimport PyList_GET_ITEM, PyList_GET_SIZE
from cpython.object cimport PyObject, PyObject_RichCompareBool, Py_EQ

def rit_impl(list xs):
    cdef list out = []
    cdef Py_ssize_t n = PyList_GET_SIZE(xs)
    cdef Py_ssize_t i = 0, j
    cdef PyObject* a
    cdef PyObject* b
    while i < n:
        a = PyList_GET_ITEM(xs, i)
        j = i + 1
        while j < n:
            b = PyList_GET_ITEM(xs, j)
            if b != a:
                if not PyObject_RichCompareBool(<object>b, <object>a, Py_EQ):
                    break
            j += 1
        out.append((<object>a, j - i))
        i = j
    return out
