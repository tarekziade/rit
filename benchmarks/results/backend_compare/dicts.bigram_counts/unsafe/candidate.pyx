# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from cpython.dict cimport PyDict_GetItem, PyDict_SetItem
from cpython.ref cimport PyObject
from cpython.long cimport PyLong_AsSsize_t
from cpython.mem cimport PyMem_Malloc, PyMem_Free

def rit_impl(list tokens):
    cdef Py_ssize_t n = len(tokens)
    cdef dict result = {}
    if n < 2:
        return result
    cdef Py_ssize_t m = n - 1
    cdef Py_ssize_t *counts = <Py_ssize_t *>PyMem_Malloc(m * sizeof(Py_ssize_t))
    if counts == NULL:
        raise MemoryError()
    cdef dict index = {}
    cdef Py_ssize_t nk = 0
    cdef Py_ssize_t i, j
    cdef str a, b, key
    cdef PyObject *p
    cdef object k
    try:
        b = <str>tokens[0]
        for i in range(m):
            a = b
            b = <str>tokens[i + 1]
            key = a + " " + b
            p = PyDict_GetItem(index, key)
            if p == NULL:
                PyDict_SetItem(index, key, nk)
                counts[nk] = 1
                nk += 1
            else:
                j = PyLong_AsSsize_t(<object>p)
                counts[j] += 1
        j = 0
        for k in index:
            PyDict_SetItem(result, k, counts[j])
            j += 1
    finally:
        PyMem_Free(counts)
    return result
