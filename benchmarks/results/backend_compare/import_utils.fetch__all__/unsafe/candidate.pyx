# cython: language_level=3, boundscheck=False, wraparound=False

cdef inline bint _is_linebreak(Py_UCS4 c):
    return (c == 10 or c == 13 or c == 11 or c == 12 or c == 0x1c or c == 0x1d
            or c == 0x1e or c == 0x85 or c == 0x2028 or c == 0x2029)


def rit_impl(file_content):
    cdef str s = file_content
    cdef Py_ssize_t end = len(s)
    cdef Py_ssize_t pos = -1
    cdef Py_ssize_t p
    cdef Py_ssize_t i, n
    cdef list lines, _all
    cdef str first, ln

    while True:
        p = s.rfind("__all__", 0, end)
        if p < 0:
            break
        if p == 0 or _is_linebreak(s[p - 1]):
            pos = p
            break
        end = p + 6

    if pos < 0:
        return []

    lines = s[pos:].splitlines()
    first = lines[0]

    if first.endswith("]"):
        return [obj.strip("\"' ") for obj in first.split("=")[1].strip(" []").split(",")]

    _all = []
    n = len(lines)
    for i in range(1, n):
        ln = lines[i]
        if ln.strip() == "]":
            return _all
        _all.append(ln.strip("\"', "))
    return _all
