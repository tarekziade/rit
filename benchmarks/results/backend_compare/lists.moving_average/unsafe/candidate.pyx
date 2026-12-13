# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
from cpython.float cimport PyFloat_AS_DOUBLE
from cpython.list cimport PyList_GET_ITEM
from cpython.ref cimport PyObject

def rit_impl(list xs, w):
    cdef Py_ssize_t n = len(xs)
    cdef list out = []
    if n == 0:
        return out
    if w > n:
        return out
    if w <= 0:
        # Fall back to the original Python implementation for these cases
        raise IndexError("unsupported window")
    cdef Py_ssize_t ww = w
    cdef double wd = <double>ww
    cdef double s = 0.0
    cdef Py_ssize_t i
    cdef PyObject* p
    # Phase 1: i < ww - 1, accumulate only
    for i in range(ww - 1):
        p = PyList_GET_ITEM(xs, i)
        s += PyFloat_AS_DOUBLE(<object>p)
    # i == ww - 1: accumulate, no subtraction, append
    i = ww - 1
    p = PyList_GET_ITEM(xs, i)
    s += PyFloat_AS_DOUBLE(<object>p)
    out.append(s / wd)
    # i >= ww: accumulate, subtract, append
    for i in range(ww, n):
        p = PyList_GET_ITEM(xs, i)
        s += PyFloat_AS_DOUBLE(<object>p)
        p = PyList_GET_ITEM(xs, i - ww)
        s -= PyFloat_AS_DOUBLE(<object>p)
        out.append(s / wd)
    return out
