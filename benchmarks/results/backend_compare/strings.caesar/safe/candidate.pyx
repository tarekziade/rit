# cython: language_level=3

cpdef str rit_impl(str text, object shift):
    cdef int s = <int>(shift % 26)
    cdef Py_ssize_t i, n
    cdef unsigned char c
    cdef unsigned char[:] v
    cdef unsigned char[:] tv
    cdef bytearray ba
    cdef bytearray tbl
    cdef Py_UCS4 ch
    cdef list res
    if text.isascii():
        tbl = bytearray(256)
        tv = tbl
        for i in range(256):
            tv[i] = <unsigned char>i
        for i in range(26):
            tv[97 + i] = <unsigned char>((i + s) % 26 + 97)
            tv[65 + i] = <unsigned char>((i + s) % 26 + 65)
        ba = bytearray(text.encode('ascii'))
        n = len(ba)
        if n == 0:
            return ""
        v = ba
        for i in range(n):
            v[i] = tv[v[i]]
        return ba.decode('ascii')
    res = []
    for ch in text:
        if 97 <= ch <= 122:
            res.append(chr((<int>ch - 97 + s) % 26 + 97))
        elif 65 <= ch <= 90:
            res.append(chr((<int>ch - 65 + s) % 26 + 65))
        else:
            res.append(ch)
    return "".join(res)
