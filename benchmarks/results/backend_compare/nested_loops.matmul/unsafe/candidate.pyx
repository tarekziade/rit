# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from cpython.float cimport PyFloat_AS_DOUBLE


def rit_impl(list a, list b):
    cdef Py_ssize_t n = len(a)
    cdef Py_ssize_t m = len(b)
    if m == 0:
        raise IndexError("list index out of range")
    cdef list b0 = b[0]
    cdef Py_ssize_t p = len(b0)
    cdef Py_ssize_t i, j, k
    cdef list r
    cdef object o
    cdef list out
    cdef list row

    if p == 0:
        out = []
        for i in range(n):
            out.append([])
        return out

    cdef double *bm = <double *> PyMem_Malloc(m * p * sizeof(double) + 1)
    cdef double *arow = <double *> PyMem_Malloc(m * sizeof(double) + 1)
    cdef double *acc = <double *> PyMem_Malloc(p * sizeof(double) + 1)
    cdef double av, t, s
    cdef double *bk
    if bm == NULL or arow == NULL or acc == NULL:
        PyMem_Free(bm)
        PyMem_Free(arow)
        PyMem_Free(acc)
        raise MemoryError()
    try:
        # Load b (row-major m x p)
        for k in range(m):
            r = b[k]
            if len(r) < p:
                raise IndexError("list index out of range")
            for j in range(p):
                o = r[j]
                if type(o) is not float:
                    raise IndexError("unsupported element")
                bm[k * p + j] = PyFloat_AS_DOUBLE(o)

        out = []
        for i in range(n):
            r = a[i]
            if len(r) < m:
                raise IndexError("list index out of range")
            for k in range(m):
                o = r[k]
                if type(o) is not float:
                    raise IndexError("unsupported element")
                arow[k] = PyFloat_AS_DOUBLE(o)
            for j in range(p):
                acc[j] = 0.0
            # Same per-element summation order (k ascending) as the original.
            for k in range(m):
                av = arow[k]
                bk = bm + k * p
                for j in range(p):
                    t = av * bk[j]
                    acc[j] = acc[j] + t
            row = [acc[j] for j in range(p)]
            out.append(row)
        return out
    finally:
        PyMem_Free(bm)
        PyMem_Free(arow)
        PyMem_Free(acc)
