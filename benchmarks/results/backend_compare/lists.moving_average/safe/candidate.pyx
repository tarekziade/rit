# cython: language_level=3

def rit_impl(list xs, w):
    cdef Py_ssize_t n = len(xs)
    cdef Py_ssize_t W, i
    cdef double s = 0.0
    cdef double dw
    cdef double x
    cdef list out
    if w < 1:
        # Rare edge cases (w <= 0): let the Python fallback handle them.
        raise OverflowError("unsupported window")
    if w > n:
        # Python: i >= w - 1 is never true, so nothing is appended.
        return []
    W = w
    dw = <double>W
    out = []
    # Warm-up phase: i < W - 1, no subtraction, no output.
    for i in range(W - 1):
        x = xs[i]
        s += x
    # i == W - 1: no subtraction yet, first output.
    x = xs[W - 1]
    s += x
    out.append(s / dw)
    # Steady state: i >= W.
    for i in range(W, n):
        x = xs[i]
        s += x
        x = xs[i - W]
        s -= x
        out.append(s / dw)
    return out
