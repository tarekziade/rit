# cython: language_level=3
import array

def rit_impl(list xs):
    cdef Py_ssize_t n = len(xs)
    if n < 2:
        return 0
    a = array.array('q', xs)
    b = array.array('q', [0]) * n
    cdef long long[:] src = a
    cdef long long[:] dst = b
    cdef long long[:] tmp
    cdef long long inv = 0
    cdef Py_ssize_t width = 1
    cdef Py_ssize_t lo, mid, hi, i, j, k
    cdef long long x, y
    while width < n:
        lo = 0
        while lo < n:
            mid = lo + width
            if mid > n:
                mid = n
            hi = mid + width
            if hi > n:
                hi = n
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                x = src[i]
                y = src[j]
                if y < x:
                    dst[k] = y
                    inv += mid - i
                    j += 1
                else:
                    dst[k] = x
                    i += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < hi:
                dst[k] = src[j]
                j += 1
                k += 1
            lo = hi
        tmp = src
        src = dst
        dst = tmp
        width *= 2
    return int(inv)
