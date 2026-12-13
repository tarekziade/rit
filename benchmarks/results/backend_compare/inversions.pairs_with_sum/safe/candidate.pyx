import array as _array_mod

cdef object _dict_path(list xs, object target):
    cdef dict seen = {}
    cdef object count = 0
    cdef object x, c
    for x in xs:
        c = seen.get(target - x)
        if c is not None:
            count += c
        seen[x] = seen.get(x, 0) + 1
    return count

def rit_impl(xs, target):
    cdef list L = xs
    cdef Py_ssize_t n = len(L)
    cdef Py_ssize_t i
    cdef long long x, mn, mx, tgt, t, size, lo, hi
    cdef long long count = 0
    cdef long long[:] cnt
    if n < 2:
        return 0
    try:
        tgt = target
        mn = L[0]
        mx = mn
        for i in range(n):
            x = L[i]
            if x < mn:
                mn = x
            elif x > mx:
                mx = x
        size = mx - mn + 1
        lo = tgt - mx
        hi = tgt - mn
    except OverflowError:
        return _dict_path(L, target)
    if size > 4000000:
        return _dict_path(L, target)
    arr = _array_mod.array('q', [0]) * size
    cnt = arr
    for i in range(n):
        x = L[i]
        t = tgt - x
        if mn <= t <= mx:
            count += cnt[t - mn]
        cnt[x - mn] += 1
    return count
