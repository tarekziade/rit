# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from cpython.mem cimport PyMem_Malloc, PyMem_Free

cdef inline bint _ascii_alnum(Py_UCS4 c) noexcept nogil:
    return (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122)

def rit_impl(text):
    cdef str s
    cdef bint ascii = text.isascii()
    if ascii:
        s = text
    else:
        s = text.lower()
    cdef Py_ssize_t n = len(s)
    cdef Py_ssize_t* counts = <Py_ssize_t*>PyMem_Malloc((n + 2) * sizeof(Py_ssize_t))
    cdef Py_ssize_t* order = <Py_ssize_t*>PyMem_Malloc((n + 2) * sizeof(Py_ssize_t))
    if counts == NULL or order == NULL:
        PyMem_Free(counts)
        PyMem_Free(order)
        raise MemoryError()
    cdef Py_ssize_t i, norder = 0, run = 0
    cdef Py_UCS4 ch
    cdef bint isal
    cdef dict result = {}
    try:
        for i in range(n + 2):
            counts[i] = 0
        if ascii:
            for ch in s:
                if _ascii_alnum(ch):
                    run += 1
                elif run:
                    if counts[run] == 0:
                        order[norder] = run
                        norder += 1
                    counts[run] += 1
                    run = 0
        else:
            for ch in s:
                if ch.isalnum():
                    run += 1
                elif run:
                    if counts[run] == 0:
                        order[norder] = run
                        norder += 1
                    counts[run] += 1
                    run = 0
        if run:
            if counts[run] == 0:
                order[norder] = run
                norder += 1
            counts[run] += 1
        for i in range(norder):
            result[order[i]] = counts[order[i]]
    finally:
        PyMem_Free(counts)
        PyMem_Free(order)
    return result
