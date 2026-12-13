# cython: language_level=3
from array import array

def rit_impl(list xs, bins, lo, hi):
    cdef long long nb
    cdef double dlo, dhi, width, x, q, span
    cdef Py_ssize_t i, n, idx
    cdef long long[:] counts
    cdef list h

    # Unusual bin counts (zero, negative, huge): defer to Python for exact semantics.
    if bins <= 0 or bins > 100000000:
        raise OverflowError("fallback")
    nb = bins
    dlo = lo
    dhi = hi
    span = dhi - dlo
    width = span / <double>nb  # raises ZeroDivisionError only if nb == 0 (excluded)

    counts = array('q', [0]) * nb
    n = len(xs)
    for i in range(n):
        x = <double>xs[i]
        if dlo <= x and x < dhi:
            if width == 0.0:
                raise ZeroDivisionError("float division by zero")
            q = (x - dlo) / width
            if q != q:
                raise ValueError("cannot convert float NaN to integer")
            if q >= <double>nb or q <= -1.0:
                raise IndexError("fallback")
            idx = <Py_ssize_t>q
            if idx < 0:
                idx = 0
            counts[idx] += 1

    h = [0] * nb
    for i in range(nb):
        h[i] = counts[i]
    return h
