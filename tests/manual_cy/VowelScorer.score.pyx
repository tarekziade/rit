def rit_impl(self, items):
    if "_prep" in self.__dict__ or "_item_score" in self.__dict__:
        raise TypeError("decline: instance override")
    cdef list xs = items
    cdef frozenset vs = self.vowels
    cdef long long w = self.weight
    cdef long long total = 0
    cdef str t
    cdef Py_UCS4 ch
    for it in xs:
        t = it.strip().lower()
        for ch in t:
            if ch in vs:
                total += w
    hi = self.max_per_item * len(xs) + 1
    return total if total < hi else hi
