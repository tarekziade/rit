from collections import Counter


cdef list _grams(str line, long long max_n):
    line = "".join(line.split())
    cdef list out = []
    cdef long long n
    for n in range(1, max_n + 1):
        out.append(Counter([line[i:i + n] for i in range(len(line) - n + 1)]))
    return out


def rit_impl(self, hyp, ref):
    if "_match" in self.__dict__:
        raise TypeError("decline: instance override")
    cdef long long order = self.order
    cdef list hs = _grams(hyp, order)
    cdef list rs = _grams(ref, order)
    cdef list stats = []
    for h, r in zip(hs, rs):
        m = 0
        for g, c in h.items():
            if g in r:
                m += min(c, r[g])
        stats.append(m)
    return stats
