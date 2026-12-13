# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from libc.stdlib cimport malloc, calloc, free
from libc.stdint cimport int64_t, int32_t
from cpython.long cimport PyLong_AsLongLong, PyLong_FromLongLong
from cpython.list cimport PyList_GET_ITEM, PyList_GET_SIZE
from cpython.dict cimport PyDict_SetItem
from cpython.object cimport PyObject


cdef object _generic(list ids, object window):
    table = {}
    n = len(ids)
    for i in range(n):
        for j in range(i + 1, min(n, i + window + 1)):
            a, b = ids[i], ids[j]
            if a > b:
                a, b = b, a
            key = a * 100000 + b
            table[key] = table.get(key, 0) + 1
    return table


def rit_impl(list ids, object window):
    cdef Py_ssize_t n = PyList_GET_SIZE(ids)
    cdef Py_ssize_t i, j, jend, w, k
    cdef long long x, mn, mx
    cdef long long R
    cdef int32_t *v = NULL
    cdef int64_t *cnt = NULL
    cdef int32_t *order = NULL
    cdef int64_t c
    cdef int32_t a, b, idx
    cdef Py_ssize_t norder = 0
    cdef dict table

    if n == 0:
        return {}

    # clamp window
    if window >= n:
        w = n
    elif window < 0:
        w = -1 if window >= -1 else -2
        # any window <= 0 means no iterations
        return {}
    else:
        w = <Py_ssize_t>window
    if w <= 0:
        return {}

    v = <int32_t*>malloc(n * sizeof(int32_t))
    if v == NULL:
        raise MemoryError()
    try:
        mn = 0
        mx = 0
        for i in range(n):
            try:
                x = PyLong_AsLongLong(<object>PyList_GET_ITEM(ids, i))
            except OverflowError:
                return _generic(ids, window)
            if i == 0:
                mn = x
                mx = x
            elif x < mn:
                mn = x
            elif x > mx:
                mx = x
        if mn < 0 or mx >= 100000 or (mx - mn + 1) > 1500:
            return _generic(ids, window)
        R = mx - mn + 1
        for i in range(n):
            v[i] = <int32_t>(PyLong_AsLongLong(<object>PyList_GET_ITEM(ids, i)) - mn)

        cnt = <int64_t*>calloc(R * R, sizeof(int64_t))
        if cnt == NULL:
            raise MemoryError()
        order = <int32_t*>malloc(((R * (R + 1)) // 2 + 1) * sizeof(int32_t))
        if order == NULL:
            raise MemoryError()

        with nogil:
            for i in range(n):
                jend = i + w + 1
                if jend > n:
                    jend = n
                a = v[i]
                for j in range(i + 1, jend):
                    b = v[j]
                    if a > b:
                        idx = <int32_t>(b * R + a)
                    else:
                        idx = <int32_t>(a * R + b)
                    c = cnt[idx]
                    if c == 0:
                        order[norder] = idx
                        norder += 1
                    cnt[idx] = c + 1

        table = {}
        for k in range(norder):
            idx = order[k]
            a = <int32_t>(idx // R)
            b = <int32_t>(idx % R)
            PyDict_SetItem(table,
                           PyLong_FromLongLong((a + mn) * 100000 + (b + mn)),
                           PyLong_FromLongLong(cnt[idx]))
        return table
    finally:
        free(v)
        if cnt != NULL:
            free(cnt)
        if order != NULL:
            free(order)
