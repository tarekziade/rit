# cython: language_level=3

cdef inline void _record(Py_ssize_t n, long long[64] cnt, list order, dict big):
    pass


def rit_impl(str text):
    cdef str s
    cdef Py_UCS4 ch
    cdef Py_ssize_t run = 0
    cdef Py_ssize_t n
    cdef long long cnt[64]
    cdef list order = []
    cdef dict big = {}
    cdef dict result = {}
    cdef bint ascii = text.isascii()
    cdef bint isal
    cdef Py_ssize_t i

    for i in range(64):
        cnt[i] = 0

    if ascii:
        s = text
    else:
        s = text.lower()

    for ch in s:
        if ascii:
            isal = (ch >= 48 and ch <= 57) or (ch >= 65 and ch <= 90) or (ch >= 97 and ch <= 122)
        else:
            isal = ch.isalnum()
        if isal:
            run += 1
        elif run:
            n = run
            run = 0
            if n < 64:
                if cnt[n] == 0:
                    order.append(n)
                cnt[n] += 1
            else:
                if n in big:
                    big[n] = big[n] + 1
                else:
                    order.append(n)
                    big[n] = 1
    if run:
        n = run
        if n < 64:
            if cnt[n] == 0:
                order.append(n)
            cnt[n] += 1
        else:
            if n in big:
                big[n] = big[n] + 1
            else:
                order.append(n)
                big[n] = 1

    for o in order:
        n = o
        if n < 64:
            result[n] = cnt[n]
        else:
            result[n] = big[n]
    return result
