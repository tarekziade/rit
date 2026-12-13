# cython: language_level=3

def rit_impl(list xs):
    cdef list out = []
    cdef Py_ssize_t i = 0
    cdef Py_ssize_t j
    cdef Py_ssize_t n = len(xs)
    cdef object cur
    cdef object v
    while i < n:
        cur = xs[i]
        j = i + 1
        while j < n:
            v = xs[j]
            if v is not cur and v != cur:
                break
            j += 1
        out.append((cur, j - i))
        i = j
    return out
