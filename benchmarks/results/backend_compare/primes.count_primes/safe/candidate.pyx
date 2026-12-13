# cython: language_level=3

def rit_impl(limit):
    cdef Py_ssize_t n, m, i, j, p, cnt
    cdef unsigned char[:] s
    if limit <= 2:
        return 0
    if limit > 2000000000:
        # Too large for a reasonable in-memory sieve; let Python handle it.
        raise OverflowError("limit too large")
    n = limit
    # Odd-only sieve: index i represents the odd number 2*i + 1, for i < m.
    m = n // 2
    buf = bytearray(m)
    s = buf
    s[0] = 1  # 1 is not prime
    i = 1
    while True:
        p = 2 * i + 1
        if p * p >= n:
            break
        if s[i] == 0:
            j = (p * p) // 2
            while j < m:
                s[j] = 1
                j += p
        i += 1
    cnt = 1  # the prime 2
    for i in range(m):
        if s[i] == 0:
            cnt += 1
    return cnt
