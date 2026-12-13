# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from cpython.unicode cimport PyUnicode_DecodeASCII

def rit_impl(str text, shift):
    cdef int s = <int>(shift % 26)   # Python floor modulo, handles big/negative ints
    cdef unsigned char table[128]
    cdef int i
    for i in range(128):
        table[i] = <unsigned char>i
    for i in range(26):
        table[97 + i] = <unsigned char>(97 + (i + s) % 26)
        table[65 + i] = <unsigned char>(65 + (i + s) % 26)

    cdef Py_ssize_t n, j
    cdef bytes b
    cdef const unsigned char* src
    cdef char* buf
    cdef Py_UCS4 ch
    cdef list res
    if text.isascii():
        b = text.encode('ascii')
        n = len(b)
        src = <const unsigned char*>(<char*>b)
        buf = <char*>PyMem_Malloc(n + 1)
        if buf == NULL:
            raise MemoryError()
        try:
            for j in range(n):
                buf[j] = <char>table[src[j]]
            return PyUnicode_DecodeASCII(buf, n, NULL)
        finally:
            PyMem_Free(buf)
    else:
        res = []
        for ch in text:
            if ch < 128:
                res.append(chr(table[ch]))
            else:
                res.append(chr(ch))
        return "".join(res)
