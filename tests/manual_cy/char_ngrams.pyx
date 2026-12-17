from collections import Counter


def rit_impl(line, max_n):
    if type(line) is not str or type(max_n) is not int:
        raise TypeError("decline: unexpected types")
    line = "".join(line.split())
    cdef list out = []
    cdef Py_ssize_t n, i, L = len(line)
    for n in range(1, max_n + 1):
        out.append(Counter([line[i:i + n] for i in range(L - n + 1)]))
    return out
