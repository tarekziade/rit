# cython: language_level=3
import array as _pyarray

cdef long long DENSE_LIMIT = 2048


def _generic(list ids, Py_ssize_t n, Py_ssize_t w):
    cdef dict table = {}
    cdef Py_ssize_t i, j, hi
    for i in range(n):
        hi = i + w + 1
        if hi > n:
            hi = n
        for j in range(i + 1, hi):
            a = ids[i]
            b = ids[j]
            if a > b:
                a, b = b, a
            key = a * 100000 + b
            table[key] = table.get(key, 0) + 1
    return table


def rit_impl(list ids, window):
    cdef Py_ssize_t n = len(ids)
    cdef Py_ssize_t w, i, j, hi, k, t
    cdef long long v, mn, mx, M, a, b, idx, size, maxdistinct, nw
    cdef long long[:] buf
    cdef long long[:] cnt
    cdef long long[:] order
    cdef dict table

    if n == 0 or window <= 0:
        return {}
    if window >= n:
        w = n
    else:
        w = window

    buf = _pyarray.array('q', [0]) * n
    mn = 0
    mx = 0
    try:
        for i in range(n):
            v = ids[i]
            buf[i] = v
            if i == 0:
                mn = v
                mx = v
            else:
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
    except OverflowError:
        return _generic(ids, n, w)

    if mn < 0 or mx >= DENSE_LIMIT:
        return _generic(ids, n, w)

    M = mx + 1
    size = M * M
    cnt = _pyarray.array('q', [0]) * size
    maxdistinct = M * (M + 1) // 2
    nw = <long long>n * <long long>w
    if nw < maxdistinct:
        maxdistinct = nw
    if maxdistinct < 1:
        maxdistinct = 1
    order = _pyarray.array('q', [0]) * maxdistinct

    k = 0
    for i in range(n):
        a = buf[i]
        hi = i + w + 1
        if hi > n:
            hi = n
        for j in range(i + 1, hi):
            b = buf[j]
            if a <= b:
                idx = a * M + b
            else:
                idx = b * M + a
            if cnt[idx] == 0:
                order[k] = idx
                k += 1
            cnt[idx] += 1

    table = {}
    for t in range(k):
        idx = order[t]
        a = idx // M
        b = idx - a * M
        table[a * 100000 + b] = cnt[idx]
    return table
