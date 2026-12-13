from cython.view cimport array as cvarray

def rit_impl(grid):
    cdef list g = <list>grid
    cdef Py_ssize_t h = len(g)
    cdef list row0 = <list>g[0]
    cdef Py_ssize_t w = len(row0)
    cdef Py_ssize_t y, x, base, n
    cdef list row, r, out
    cdef double v

    if h < 3 or w < 3:
        return [[0.0] * w for _ in range(h)]

    n = h * w
    cdef double[::1] buf = cvarray(shape=(n,), itemsize=sizeof(double), format="d")

    for y in range(h):
        row = <list>g[y]
        if len(row) < w:
            raise IndexError("list index out of range")
        base = y * w
        for x in range(w):
            buf[base + x] = <double>row[x]

    out = [None] * h
    out[0] = [0.0] * w
    out[h - 1] = [0.0] * w
    for y in range(1, h - 1):
        r = [0.0] * w
        base = y * w
        for x in range(1, w - 1):
            v = (buf[base - w + x] + buf[base + w + x] + buf[base + x - 1]
                 + buf[base + x + 1] + buf[base + x]) / 5.0
            r[x] = v
        out[y] = r
    return out
