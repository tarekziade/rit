def rit_impl(self, a, b):
    if type(a) is not str or type(b) is not str:
        raise TypeError("decline")
    cdef Py_ssize_t lb = len(b), j
    cdef list cur = [0] * lb
    cdef long long n = 0, i
    cdef Py_UCS4 x
    for i, x in enumerate(a):
        for j in range(lb):
            if x == b[j]:
                cur[j] += 1
                n += i ^ j
    return n + sum(cur)
