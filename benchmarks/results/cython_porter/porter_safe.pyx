# cython: language_level=3

_NLTK = "NLTK_EXTENSIONS"
_MARTIN = "MARTIN_EXTENSIONS"
_ORIG = "ORIGINAL_ALGORITHM"

cdef dict _POOL = {
    "sky": "sky", "skies": "sky",
    "dying": "die",
    "lying": "lie",
    "tying": "tie",
    "news": "news",
    "innings": "inning", "inning": "inning",
    "outings": "outing", "outing": "outing",
    "cannings": "canning", "canning": "canning",
    "howe": "howe",
    "proceed": "proceed",
    "exceed": "exceed",
    "succeed": "succeed",
}


cdef inline bint _isv(Py_UCS4 c):
    return c == u'a' or c == u'e' or c == u'i' or c == u'o' or c == u'u'


cdef bint _cons(str w, Py_ssize_t i):
    cdef Py_UCS4 c = w[i]
    cdef bint neg = False
    if _isv(c):
        return False
    if c == u'y':
        while i > 0:
            c = w[i]
            if c != u'y':
                break
            neg = not neg
            i -= 1
        c = w[i]
        return (not _isv(c)) != neg
    return True


cdef Py_ssize_t _measure(str w, Py_ssize_t n):
    cdef Py_ssize_t i
    cdef Py_ssize_t m = 0
    cdef bint prev_v = False
    cdef bint prev_c = True
    cdef bint cons
    cdef Py_UCS4 c
    for i in range(n):
        c = w[i]
        if _isv(c):
            cons = False
        elif c == u'y':
            cons = (i == 0) or (not prev_c)
        else:
            cons = True
        if cons and prev_v:
            m += 1
        prev_v = not cons
        prev_c = cons
    return m


cdef bint _contains_vowel(str w, Py_ssize_t n):
    cdef Py_ssize_t i
    cdef bint prev_c = True
    cdef bint cons
    cdef Py_UCS4 c
    for i in range(n):
        c = w[i]
        if _isv(c):
            return True
        elif c == u'y':
            cons = (i == 0) or (not prev_c)
            if not cons:
                return True
        else:
            cons = True
        prev_c = cons
    return False


cdef bint _ends_cvc(str w, Py_ssize_t n, bint nltk):
    cdef Py_UCS4 c
    if n >= 3 and _cons(w, n - 3) and (not _cons(w, n - 2)) and _cons(w, n - 1):
        c = w[n - 1]
        if c != u'w' and c != u'x' and c != u'y':
            return True
    if nltk and n == 2 and (not _cons(w, 0)) and _cons(w, 1):
        return True
    return False


cdef bint _ends(str w, Py_ssize_t n, str suf):
    cdef Py_ssize_t k = len(suf)
    cdef Py_ssize_t j
    cdef Py_ssize_t off
    cdef Py_UCS4 a, b
    if k > n:
        return False
    off = n - k
    for j in range(k):
        a = w[off + j]
        b = suf[j]
        if a != b:
            return False
    return True


cdef str _r0(str w, Py_ssize_t n, Py_ssize_t k, str rep):
    if _measure(w, n - k) > 0:
        return w[:n - k] + rep
    return w


cdef str _r1(str w, Py_ssize_t n, Py_ssize_t k):
    if _measure(w, n - k) > 1:
        return w[:n - k]
    return w


cdef str _step1a(str w, int mode):
    cdef Py_ssize_t n = len(w)
    if mode == 0 and n == 4 and _ends(w, n, "ies"):
        return w[:1] + "ie"
    if _ends(w, n, "sses"):
        return w[:n - 2]
    if _ends(w, n, "ies"):
        return w[:n - 2]
    if _ends(w, n, "ss"):
        return w
    if _ends(w, n, "s"):
        return w[:n - 1]
    return w


cdef str _step1b(str w, int mode):
    cdef Py_ssize_t n = len(w)
    cdef Py_ssize_t m
    cdef str s
    cdef Py_UCS4 c, c2
    if mode == 0 and _ends(w, n, "ied"):
        if n == 4:
            return w[:n - 3] + "ie"
        return w[:n - 3] + "i"
    if _ends(w, n, "eed"):
        if _measure(w, n - 3) > 0:
            return w[:n - 1]
        return w
    if _ends(w, n, "ed") and _contains_vowel(w, n - 2):
        s = w[:n - 2]
    elif _ends(w, n, "ing") and _contains_vowel(w, n - 3):
        s = w[:n - 3]
    else:
        return w
    m = len(s)
    if _ends(s, m, "at") or _ends(s, m, "bl") or _ends(s, m, "iz"):
        return s + "e"
    if m >= 2:
        c = s[m - 1]
        c2 = s[m - 2]
        if c == c2 and _cons(s, m - 1):
            if c == u'l' or c == u's' or c == u'z':
                return s
            return s[:m - 1]
    if _ends(s, m, "*d"):
        return s[:m - 2] + "d"
    if _measure(s, m) == 1 and _ends_cvc(s, m, mode == 0):
        return s + "e"
    return s


cdef str _step1c(str w, int mode):
    cdef Py_ssize_t n = len(w)
    cdef bint ok
    if _ends(w, n, "y"):
        if mode == 0:
            ok = (n - 1) > 1 and _cons(w, n - 2)
        else:
            ok = _contains_vowel(w, n - 1)
        if ok:
            return w[:n - 1] + "i"
    return w


cdef str _step2(str w, int mode):
    cdef Py_ssize_t n = len(w)
    cdef Py_UCS4 c
    if n == 0:
        return w
    if mode == 0 and _ends(w, n, "alli") and _measure(w, n - 4) > 0:
        w = w[:n - 2]
        n -= 2
    c = w[n - 1]
    if c == u'l':
        if _ends(w, n, "ational"):
            return _r0(w, n, 7, "ate")
        if _ends(w, n, "tional"):
            return _r0(w, n, 6, "tion")
        return w
    if c == u'i':
        if _ends(w, n, "enci"):
            return _r0(w, n, 4, "ence")
        if _ends(w, n, "anci"):
            return _r0(w, n, 4, "ance")
        if mode == 2:
            if _ends(w, n, "abli"):
                return _r0(w, n, 4, "able")
        else:
            if _ends(w, n, "bli"):
                return _r0(w, n, 3, "ble")
        if _ends(w, n, "alli"):
            return _r0(w, n, 4, "al")
        if _ends(w, n, "entli"):
            return _r0(w, n, 5, "ent")
        if _ends(w, n, "eli"):
            return _r0(w, n, 3, "e")
        if _ends(w, n, "ousli"):
            return _r0(w, n, 5, "ous")
        if _ends(w, n, "aliti"):
            return _r0(w, n, 5, "al")
        if _ends(w, n, "iviti"):
            return _r0(w, n, 5, "ive")
        if _ends(w, n, "biliti"):
            return _r0(w, n, 6, "ble")
        if mode == 0:
            if _ends(w, n, "fulli"):
                return _r0(w, n, 5, "ful")
            if _ends(w, n, "logi"):
                if _measure(w, n - 3) > 0:
                    return w[:n - 4] + "log"
                return w
        elif mode == 1:
            if _ends(w, n, "logi"):
                return _r0(w, n, 4, "log")
        return w
    if c == u'r':
        if _ends(w, n, "izer"):
            return _r0(w, n, 4, "ize")
        if _ends(w, n, "ator"):
            return _r0(w, n, 4, "ate")
        return w
    if c == u'n':
        if _ends(w, n, "ization"):
            return _r0(w, n, 7, "ize")
        if _ends(w, n, "ation"):
            return _r0(w, n, 5, "ate")
        return w
    if c == u'm':
        if _ends(w, n, "alism"):
            return _r0(w, n, 5, "al")
        return w
    if c == u's':
        if _ends(w, n, "iveness"):
            return _r0(w, n, 7, "ive")
        if _ends(w, n, "fulness"):
            return _r0(w, n, 7, "ful")
        if _ends(w, n, "ousness"):
            return _r0(w, n, 7, "ous")
        return w
    return w


cdef str _step3(str w):
    cdef Py_ssize_t n = len(w)
    cdef Py_UCS4 c
    if n == 0:
        return w
    c = w[n - 1]
    if c == u'e':
        if _ends(w, n, "icate"):
            return _r0(w, n, 5, "ic")
        if _ends(w, n, "ative"):
            return _r0(w, n, 5, "")
        if _ends(w, n, "alize"):
            return _r0(w, n, 5, "al")
        return w
    if c == u'i':
        if _ends(w, n, "iciti"):
            return _r0(w, n, 5, "ic")
        return w
    if c == u'l':
        if _ends(w, n, "ical"):
            return _r0(w, n, 4, "ic")
        if _ends(w, n, "ful"):
            return _r0(w, n, 3, "")
        return w
    if c == u's':
        if _ends(w, n, "ness"):
            return _r0(w, n, 4, "")
        return w
    return w


cdef str _step4(str w):
    cdef Py_ssize_t n = len(w)
    cdef Py_UCS4 c
    if n == 0:
        return w
    c = w[n - 1]
    if c == u'l':
        if _ends(w, n, "al"):
            return _r1(w, n, 2)
        return w
    if c == u'e':
        if _ends(w, n, "ance"):
            return _r1(w, n, 4)
        if _ends(w, n, "ence"):
            return _r1(w, n, 4)
        if _ends(w, n, "able"):
            return _r1(w, n, 4)
        if _ends(w, n, "ible"):
            return _r1(w, n, 4)
        if _ends(w, n, "ate"):
            return _r1(w, n, 3)
        if _ends(w, n, "ive"):
            return _r1(w, n, 3)
        if _ends(w, n, "ize"):
            return _r1(w, n, 3)
        return w
    if c == u'r':
        if _ends(w, n, "er"):
            return _r1(w, n, 2)
        return w
    if c == u'c':
        if _ends(w, n, "ic"):
            return _r1(w, n, 2)
        return w
    if c == u't':
        if _ends(w, n, "ant"):
            return _r1(w, n, 3)
        if _ends(w, n, "ement"):
            return _r1(w, n, 5)
        if _ends(w, n, "ment"):
            return _r1(w, n, 4)
        if _ends(w, n, "ent"):
            return _r1(w, n, 3)
        return w
    if c == u'n':
        if _ends(w, n, "ion"):
            if _measure(w, n - 3) > 1:
                c = w[n - 4]
                if c == u's' or c == u't':
                    return w[:n - 3]
            return w
        return w
    if c == u'u':
        if _ends(w, n, "ou"):
            return _r1(w, n, 2)
        return w
    if c == u'm':
        if _ends(w, n, "ism"):
            return _r1(w, n, 3)
        return w
    if c == u'i':
        if _ends(w, n, "iti"):
            return _r1(w, n, 3)
        return w
    if c == u's':
        if _ends(w, n, "ous"):
            return _r1(w, n, 3)
        return w
    return w


cdef str _step5a(str w, int mode):
    cdef Py_ssize_t n = len(w)
    cdef Py_ssize_t m
    if _ends(w, n, "e"):
        m = _measure(w, n - 1)
        if m > 1:
            return w[:n - 1]
        if m == 1 and not _ends_cvc(w, n - 1, mode == 0):
            return w[:n - 1]
    return w


cdef str _step5b(str w):
    cdef Py_ssize_t n = len(w)
    if _ends(w, n, "ll"):
        if _measure(w, n - 1) > 1:
            return w[:n - 1]
        return w
    return w


cdef class PorterStemmer:
    NLTK_EXTENSIONS = "NLTK_EXTENSIONS"
    MARTIN_EXTENSIONS = "MARTIN_EXTENSIONS"
    ORIGINAL_ALGORITHM = "ORIGINAL_ALGORITHM"

    cdef public object mode
    cdef public object pool
    cdef public object vowels
    cdef int _m

    def __init__(self, mode=_NLTK):
        if mode not in (_NLTK, _MARTIN, _ORIG):
            raise ValueError(
                "Mode must be one of PorterStemmer.NLTK_EXTENSIONS, "
                "PorterStemmer.MARTIN_EXTENSIONS, or "
                "PorterStemmer.ORIGINAL_ALGORITHM"
            )
        self.mode = mode
        if mode == _NLTK:
            self._m = 0
            self.pool = dict(_POOL)
        elif mode == _MARTIN:
            self._m = 1
            self.pool = None
        else:
            self._m = 2
            self.pool = None
        self.vowels = frozenset(["a", "e", "i", "o", "u"])

    def stem(self, word, to_lowercase=True):
        cdef str s
        cdef int mode = self._m
        if to_lowercase:
            s = word.lower()
        else:
            s = word
        if mode == 0:
            r = _POOL.get(s)
            if r is not None:
                return r
        if mode != 2 and len(word) <= 2:
            return s
        s = _step1a(s, mode)
        s = _step1b(s, mode)
        s = _step1c(s, mode)
        s = _step2(s, mode)
        s = _step3(s)
        s = _step4(s)
        s = _step5a(s, mode)
        s = _step5b(s)
        return s

    def __repr__(self):
        return "<PorterStemmer>"
