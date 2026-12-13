# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from cpython.list cimport PyList_GET_SIZE, PyList_GET_ITEM

cdef long long _merge_count(long long* a, long long* tmp, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t width, lo, mid, hi, i, j, k
    cdef long long inv = 0
    cdef long long* src = a
    cdef long long* dst = tmp
    cdef long long* sw
    width = 1
    while width < n:
        lo = 0
        while lo < n:
            mid = lo + width
            if mid > n:
                mid = n
            hi = lo + 2 * width
            if hi > n:
                hi = n
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                if src[i] <= src[j]:
                    dst[k] = src[i]
                    i += 1
                else:
                    dst[k] = src[j]
                    inv += mid - i
                    j += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < hi:
                dst[k] = src[j]
                j += 1
                k += 1
            lo += 2 * width
        sw = src
        src = dst
        dst = sw
        width *= 2
    return inv

def rit_impl(list xs):
    cdef Py_ssize_t n = PyList_GET_SIZE(xs)
    cdef Py_ssize_t i
    cdef long long inv
    if n < 2:
        return 0
    cdef long long* buf = <long long*>PyMem_Malloc(2 * n * sizeof(long long))
    if buf == NULL:
        raise MemoryError()
    try:
        for i in range(n):
            buf[i] = <long long>(<object>PyList_GET_ITEM(xs, i))
        with nogil:
            inv = _merge_count(buf, buf + n, n)
    finally:
        PyMem_Free(buf)
    return inv
