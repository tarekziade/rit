# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
from cpython.float cimport PyFloat_AS_DOUBLE
from cpython.mem cimport PyMem_Malloc, PyMem_Free


def rit_impl(list grid):
    cdef Py_ssize_t h = len(grid)
    if h == 0:
        raise IndexError("list index out of range")
    cdef list row0 = <list>grid[0]
    cdef Py_ssize_t w = len(row0)
    cdef Py_ssize_t y, x
    cdef list out, orow, grow
    cdef object zero = 0.0
    cdef object v
    cdef double* buf
    cdef double* up
    cdef double* mid
    cdef double* dn

    out = []
    if h < 3 or w < 3:
        for y in range(h):
            out.append([zero] * w)
        return out

    buf = <double*>PyMem_Malloc(h * w * sizeof(double))
    if buf == NULL:
        raise MemoryError()
    try:
        for y in range(h):
            grow = <list>grid[y]
            if len(grow) < w:
                raise IndexError("list index out of range")
            mid = buf + y * w
            for x in range(w):
                v = grow[x]
                if type(v) is not float:
                    raise IndexError("non-float")
                mid[x] = PyFloat_AS_DOUBLE(v)

        for y in range(h):
            orow = [zero] * w
            if y != 0 and y != h - 1:
                up = buf + (y - 1) * w
                mid = buf + y * w
                dn = buf + (y + 1) * w
                for x in range(1, w - 1):
                    orow[x] = ((((up[x] + dn[x]) + mid[x - 1]) + mid[x + 1]) + mid[x]) / 5.0
            out.append(orow)
    finally:
        PyMem_Free(buf)
    return out
