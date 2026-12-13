# cython: language_level=3
from cython.view cimport array as cvarray

def rit_impl(list a, list b):
    cdef Py_ssize_t n = len(a)
    cdef Py_ssize_t m = len(b)
    cdef list b0 = b[0]          # IndexError if b is empty (same as Python)
    cdef Py_ssize_t p = len(b0)
    cdef Py_ssize_t i, j, k
    cdef list row
    cdef list out
    cdef double s, t

    if p == 0:
        # inner loops never index anything
        out = []
        for i in range(n):
            out.append([])
        return out

    if n == 0:
        return []

    # Validate shapes: any short row means Python raises IndexError somewhere.
    for i in range(n):
        if len(<list>a[i]) < m:
            raise IndexError("list index out of range")
    for k in range(m):
        if len(<list>b[k]) < p:
            raise IndexError("list index out of range")

    if m == 0:
        out = []
        for i in range(n):
            row = []
            for j in range(p):
                row.append(0.0)
            out.append(row)
        return out

    cdef double[:, ::1] A = cvarray(shape=(n, m), itemsize=sizeof(double), format="d")
    cdef double[:, ::1] BT = cvarray(shape=(p, m), itemsize=sizeof(double), format="d")

    for i in range(n):
        row = <list>a[i]
        for k in range(m):
            A[i, k] = <double>row[k]
    for k in range(m):
        row = <list>b[k]
        for j in range(p):
            BT[j, k] = <double>row[j]

    out = []
    for i in range(n):
        row = []
        for j in range(p):
            s = 0.0
            for k in range(m):
                t = A[i, k] * BT[j, k]
                s = s + t
            row.append(s)
        out.append(row)
    return out
