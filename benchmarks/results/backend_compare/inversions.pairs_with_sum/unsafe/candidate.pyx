# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from cpython.mem cimport PyMem_Calloc, PyMem_Free
from cpython.list cimport PyList_GET_SIZE, PyList_GET_ITEM
from libc.stdint cimport int64_t

cdef object _generic(list xs, object target):
    cdef dict seen = {}
    cdef Py_ssize_t i, n = len(xs)
    cdef object total = 0
    cdef long long cnt = 0
    cdef object x, c
    for i in range(n):
        x = xs[i]
        c = seen.get(target - x)
        if c is not None:
            cnt += <long long>c
        c = seen.get(x)
        if c is None:
            seen[x] = 1
        else:
            seen[x] = c + 1
    return cnt

def rit_impl(list xs, object target):
    cdef Py_ssize_t n = PyList_GET_SIZE(xs)
    cdef Py_ssize_t i
    cdef int64_t LIM = (<int64_t>1) << 62
    cdef int64_t t, v, mn, mx, d, rng
    cdef int64_t *vals
    cdef unsigned int *cnt
    cdef long long count = 0
    cdef bint ok = True

    if n < 2:
        return 0
    try:
        t = <int64_t>target
    except OverflowError:
        return _generic(xs, target)
    if t >= LIM or t <= -LIM:
        return _generic(xs, target)

    vals = <int64_t*>PyMem_Calloc(n, sizeof(int64_t))
    if vals == NULL:
        raise MemoryError()
    try:
        for i in range(n):
            try:
                v = <int64_t>(<object>PyList_GET_ITEM(xs, i))
            except OverflowError:
                ok = False
                break
            if v >= LIM or v <= -LIM:
                ok = False
                break
            vals[i] = v
        if not ok:
            return _generic(xs, target)
        mn = vals[0]
        mx = vals[0]
        for i in range(1, n):
            v = vals[i]
            if v < mn:
                mn = v
            elif v > mx:
                mx = v
        rng = mx - mn + 1
        if rng > 4 * <int64_t>n + 1000000:
            return _generic(xs, target)
        cnt = <unsigned int*>PyMem_Calloc(<size_t>rng, sizeof(unsigned int))
        if cnt == NULL:
            raise MemoryError()
        try:
            for i in range(n):
                v = vals[i]
                d = t - v
                if d >= mn and d <= mx:
                    count += cnt[d - mn]
                cnt[v - mn] += 1
        finally:
            PyMem_Free(cnt)
        return count
    finally:
        PyMem_Free(vals)
