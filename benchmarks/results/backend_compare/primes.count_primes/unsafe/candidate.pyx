# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from libc.string cimport memset
from libc.math cimport sqrt

DEF SEG = 32768

def rit_impl(limit):
    if limit <= 2:
        return 0
    if limit > 1000000000000:
        raise OverflowError("limit too large")
    cdef long long n = limit - 1
    cdef long long r = <long long>sqrt(<double>n)
    while r * r > n:
        r -= 1
    while (r + 1) * (r + 1) <= n:
        r += 1

    cdef long long count = 1  # prime 2
    cdef long long maxidx = (n - 1) // 2
    cdef long long i, j, p, lo, hi, k, nprimes = 0, c
    cdef unsigned char* small = NULL
    cdef long long* primes = NULL
    cdef long long* nxt = NULL
    cdef unsigned char* seg = NULL

    try:
        small = <unsigned char*>PyMem_Malloc(r + 1)
        if small == NULL:
            raise MemoryError()
        memset(small, 1, r + 1)
        i = 2
        while i * i <= r:
            if small[i]:
                j = i * i
                while j <= r:
                    small[j] = 0
                    j += i
            i += 1
        c = 0
        i = 3
        while i <= r:
            if small[i]:
                c += 1
            i += 2
        primes = <long long*>PyMem_Malloc((c + 1) * sizeof(long long))
        nxt = <long long*>PyMem_Malloc((c + 1) * sizeof(long long))
        seg = <unsigned char*>PyMem_Malloc(SEG)
        if primes == NULL or nxt == NULL or seg == NULL:
            raise MemoryError()
        i = 3
        while i <= r:
            if small[i]:
                primes[nprimes] = i
                nxt[nprimes] = (i * i - 1) // 2
                nprimes += 1
            i += 2

        lo = 1
        while lo <= maxidx:
            hi = lo + SEG
            if hi > maxidx + 1:
                hi = maxidx + 1
            memset(seg, 1, hi - lo)
            for k in range(nprimes):
                p = primes[k]
                j = nxt[k]
                while j < hi:
                    seg[j - lo] = 0
                    j += p
                nxt[k] = j
            for i in range(hi - lo):
                count += seg[i]
            lo = hi
    finally:
        if small != NULL:
            PyMem_Free(small)
        if primes != NULL:
            PyMem_Free(primes)
        if nxt != NULL:
            PyMem_Free(nxt)
        if seg != NULL:
            PyMem_Free(seg)
    return count
