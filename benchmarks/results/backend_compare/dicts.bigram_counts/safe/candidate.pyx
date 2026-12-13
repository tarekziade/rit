# cython: language_level=3
import array

def rit_impl(list tokens):
    cdef Py_ssize_t n = len(tokens)
    cdef dict result = {}
    if n < 2:
        return result
    cdef Py_ssize_t m = n - 1
    cdef object arr
    arr = array.array('q', [0])
    arr = arr.__mul__(m)
    cdef long long[:] cnt = arr
    cdef dict outer = {}
    cdef dict inner
    cdef list order_a = []
    cdef list order_b = []
    cdef Py_ssize_t npairs = 0
    cdef Py_ssize_t i, k
    cdef object a, b, d, idx, key, v

    a = tokens[0]
    d = outer.get(a)
    if d is None:
        inner = {}
        outer[a] = inner
    else:
        inner = <dict>d
    for i in range(1, n):
        b = tokens[i]
        idx = inner.get(b)
        if idx is None:
            inner[b] = npairs
            order_a.append(a)
            order_b.append(b)
            cnt[npairs] = 1
            npairs += 1
        else:
            k = <Py_ssize_t>idx
            cnt[k] += 1
        a = b
        d = outer.get(a)
        if d is None:
            inner = {}
            outer[a] = inner
        else:
            inner = <dict>d

    for k in range(npairs):
        key = (<str>order_a[k]) + " " + (<str>order_b[k])
        v = result.get(key)
        if v is None:
            result[key] = cnt[k]
        else:
            result[key] = v + cnt[k]
    return result
