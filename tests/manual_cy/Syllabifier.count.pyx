def rit_impl(self, word, floor):
    if type(floor) is not int:
        raise TypeError("decline")
    if "_is_vowel" in self.__dict__:
        raise TypeError("decline: instance override")
    cdef str w = word.lower()
    exc = self.exceptions
    if w in exc:
        return exc[w]
    if len(w) < self.min_len:
        return floor
    cdef frozenset vs = self.vowels
    cdef long long n = 0
    cdef bint prev = False
    cdef bint v
    cdef Py_UCS4 ch
    for ch in w:
        v = ch in vs
        if v and not prev:
            n += 1
        prev = v
    if w.endswith("e") and n > 1 and not w.endswith("le"):
        n -= 1
    return max(n, floor)
