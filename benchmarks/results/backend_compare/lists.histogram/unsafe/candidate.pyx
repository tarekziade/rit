# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from libc.string cimport memset

def rit_impl(xs, bins, lo, hi):
    cdef Py_ssize_t b = bins          # OverflowError on huge ints -> fallback
    cdef double dlo = lo
    cdef double dhi = hi
    cdef double width, q, v, bd
    cdef Py_ssize_t i, idx, n
    cdef Py_ssize_t* counts
    cdef list L = xs
    cdef list h

    if b > (1 << 26):
        raise OverflowError("bins too large")
    if b == 0:
        raise ZeroDivisionError("division by zero")
    bd = <double>b
    width = (dhi - dlo) / bd

    if b < 0:
        # h is empty; any in-range element gives IndexError
        for o in L:
            v = <double>o
            if dlo <= v < dhi:
                raise IndexError("list index out of range")
        return []

    counts = <Py_ssize_t*>PyMem_Malloc(b * sizeof(Py_ssize_t))
    if counts == NULL:
        raise MemoryError()
    try:
        memset(counts, 0, b * sizeof(Py_ssize_t))
        for o in L:
            v = <double>o
            if dlo <= v < dhi:
                q = (v - dlo) / width
                if not (q >= 0.0 and q < bd):
                    raise IndexError("list index out of range")
                idx = <Py_ssize_t>q
                if idx >= b:
                    raise IndexError("list index out of range")
                counts[idx] += 1
        h = [0] * b
        for i in range(b):
            if counts[i] != 0:
                h[i] = counts[i]
        return h
    finally:
        PyMem_Free(counts)
