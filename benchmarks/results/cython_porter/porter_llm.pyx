# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""
Porter Stemmer (Cython port of NLTK's nltk.stem.porter.PorterStemmer).

Every rule is unrolled into direct C-level code that works on a Py_UCS4
buffer holding the (lowercased) word. Each step only truncates the word
and/or writes ASCII replacement characters at its end. The result is
therefore built as  original[:p] + ascii_tail,  where p is the lowest
position that was ever changed.
"""

cimport cython
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from cpython.unicode cimport PyUnicode_DecodeASCII

cdef enum:
    M_NLTK = 0
    M_MARTIN = 1
    M_ORIG = 2
    STACK_N = 64

ctypedef struct Buf:
    Py_UCS4* w
    Py_ssize_t n      # current length
    Py_ssize_t p      # lowest position whose content differs from the source
    int mode


cdef dict _IRREGULAR = {
    "sky": ["sky", "skies"],
    "die": ["dying"],
    "lie": ["lying"],
    "tie": ["tying"],
    "news": ["news"],
    "inning": ["innings", "inning"],
    "outing": ["outings", "outing"],
    "canning": ["cannings", "canning"],
    "howe": ["howe"],
    "proceed": ["proceed"],
    "exceed": ["exceed"],
    "succeed": ["succeed"],
}


cdef dict _build_pool():
    cdef dict pool = {}
    for key in _IRREGULAR:
        for val in _IRREGULAR[key]:
            pool[val] = key
    return pool


# ---------------------------------------------------------------------------
# character classification
# ---------------------------------------------------------------------------

cdef inline bint _v(Py_UCS4 c) noexcept:
    # a e i o u
    return c == 97 or c == 101 or c == 105 or c == 111 or c == 117


cdef inline bint _is_cons(const Py_UCS4* w, Py_ssize_t i) noexcept:
    cdef Py_UCS4 c = w[i]
    cdef bint neg
    if _v(c):
        return False
    if c != 121:  # 'y'
        return True
    neg = False
    while i > 0 and w[i] == 121:
        neg = not neg
        i -= 1
    return (not _v(w[i])) != neg


cdef inline Py_ssize_t _measure(const Py_UCS4* w, Py_ssize_t n) noexcept:
    cdef Py_ssize_t i, m = 0
    cdef bint cons, prev = True
    cdef Py_UCS4 c
    for i in range(n):
        c = w[i]
        if _v(c):
            cons = False
        elif c == 121:
            cons = True if i == 0 else (not prev)
        else:
            cons = True
        if cons and i > 0 and not prev:
            m += 1
        prev = cons
    return m


cdef inline bint _contains_vowel(const Py_UCS4* w, Py_ssize_t n) noexcept:
    cdef Py_ssize_t i
    cdef bint cons, prev = True
    cdef Py_UCS4 c
    for i in range(n):
        c = w[i]
        if _v(c):
            return True
        elif c == 121:
            cons = True if i == 0 else (not prev)
            if not cons:
                return True
        else:
            cons = True
        prev = cons
    return False


cdef inline bint _ends_cvc(const Py_UCS4* w, Py_ssize_t n, int mode) noexcept:
    cdef Py_UCS4 c
    if n >= 3:
        c = w[n - 1]
        if (_is_cons(w, n - 3) and not _is_cons(w, n - 2) and _is_cons(w, n - 1)
                and c != 119 and c != 120 and c != 121):  # w x y
            return True
    if mode == M_NLTK and n == 2 and not _is_cons(w, 0) and _is_cons(w, 1):
        return True
    return False


# ---------------------------------------------------------------------------
# buffer helpers
# ---------------------------------------------------------------------------

cdef inline bint _ends(Buf* b, const char* s, Py_ssize_t sl) noexcept:
    cdef Py_ssize_t j, k
    if b.n < sl:
        return False
    k = b.n - sl
    j = sl - 1
    while j >= 0:
        if b.w[k + j] != <Py_UCS4>(<unsigned char>s[j]):
            return False
        j -= 1
    return True


cdef inline void _set(Buf* b, Py_ssize_t k, const char* r, Py_ssize_t rl) noexcept:
    """Truncate to length k, then append ASCII replacement r."""
    cdef Py_ssize_t j
    cdef Py_UCS4 c
    for j in range(rl):
        c = <Py_UCS4>(<unsigned char>r[j])
        if b.w[k + j] != c:
            b.w[k + j] = c
            if k + j < b.p:
                b.p = k + j
    b.n = k + rl


cdef inline bint _rule(Buf* b, const char* s, Py_ssize_t sl,
                       const char* r, Py_ssize_t rl, Py_ssize_t thr) noexcept:
    """Returns True if suffix matched (whether or not condition held)."""
    cdef Py_ssize_t k
    if not _ends(b, s, sl):
        return False
    k = b.n - sl
    if _measure(b.w, k) > thr:
        _set(b, k, r, rl)
    return True


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------

cdef void _step1a(Buf* b) noexcept:
    if b.n == 0:
        return
    if b.w[b.n - 1] != 115:  # 's'
        return
    if b.mode == M_NLTK and b.n == 4 and _ends(b, b"ies", 3):
        b.n -= 1          # ies -> ie
        return
    if _ends(b, b"sses", 4):
        b.n -= 2          # sses -> ss
        return
    if _ends(b, b"ies", 3):
        b.n -= 2          # ies -> i
        return
    if _ends(b, b"ss", 2):
        return
    b.n -= 1              # s ->


cdef void _step1b(Buf* b) noexcept:
    cdef Py_UCS4* w = b.w
    cdef Py_ssize_t n = b.n
    cdef Py_UCS4 c
    if b.mode == M_NLTK and _ends(b, b"ied", 3):
        if n == 4:
            b.n = n - 1   # ied -> ie
        else:
            b.n = n - 2   # ied -> i
        return

    if _ends(b, b"eed", 3):
        if _measure(w, n - 3) > 0:
            b.n = n - 1   # eed -> ee
        return

    if _ends(b, b"ed", 2) and _contains_vowel(w, n - 2):
        n = n - 2
    elif _ends(b, b"ing", 3) and _contains_vowel(w, n - 3):
        n = n - 3
    else:
        return

    b.n = n
    if _ends(b, b"at", 2) or _ends(b, b"bl", 2) or _ends(b, b"iz", 2):
        _set(b, n, b"e", 1)
        return
    # *d rule
    if n >= 2 and w[n - 1] == w[n - 2] and _is_cons(w, n - 1):
        c = w[n - 1]
        if c != 108 and c != 115 and c != 122:  # l s z
            b.n = n - 1
        return
    # literal "*d" suffix (quirk of the rule-list implementation)
    if _ends(b, b"*d", 2):
        _set(b, n - 2, b"d", 1)
        return
    # (m=1 and *o) -> E
    if _measure(w, n) == 1 and _ends_cvc(w, n, b.mode):
        _set(b, n, b"e", 1)


cdef void _step1c(Buf* b) noexcept:
    cdef Py_ssize_t n = b.n
    cdef Py_ssize_t k
    cdef bint cond
    if n == 0 or b.w[n - 1] != 121:  # 'y'
        return
    k = n - 1
    if b.mode == M_NLTK:
        cond = k > 1 and _is_cons(b.w, k - 1)
    else:
        cond = _contains_vowel(b.w, k)
    if cond:
        _set(b, k, b"i", 1)


cdef void _step2(Buf* b) noexcept:
    cdef int mode = b.mode
    cdef Py_UCS4 c
    if mode == M_NLTK:
        if _ends(b, b"alli", 4) and _measure(b.w, b.n - 4) > 0:
            b.n -= 2      # alli -> al, then run step2 again
    if b.n == 0:
        return
    c = b.w[b.n - 1]
    if c == 108:  # 'l'
        if _rule(b, b"ational", 7, b"ate", 3, 0): return
        _rule(b, b"tional", 6, b"tion", 4, 0)
        return
    if c == 105:  # 'i'
        if _rule(b, b"enci", 4, b"ence", 4, 0): return
        if _rule(b, b"anci", 4, b"ance", 4, 0): return
        if mode == M_ORIG:
            if _rule(b, b"abli", 4, b"able", 4, 0): return
        else:
            if _rule(b, b"bli", 3, b"ble", 3, 0): return
        if _rule(b, b"alli", 4, b"al", 2, 0): return
        if _rule(b, b"entli", 5, b"ent", 3, 0): return
        if _rule(b, b"eli", 3, b"e", 1, 0): return
        if _rule(b, b"ousli", 5, b"ous", 3, 0): return
        if _rule(b, b"aliti", 5, b"al", 2, 0): return
        if _rule(b, b"iviti", 5, b"ive", 3, 0): return
        if _rule(b, b"biliti", 6, b"ble", 3, 0): return
        if mode == M_NLTK:
            if _rule(b, b"fulli", 5, b"ful", 3, 0): return
            if _ends(b, b"logi", 4):
                if _measure(b.w, b.n - 3) > 0:
                    b.n -= 1  # logi -> log
                return
        elif mode == M_MARTIN:
            if _ends(b, b"logi", 4):
                if _measure(b.w, b.n - 4) > 0:
                    b.n -= 1
                return
        return
    if c == 114:  # 'r'
        if _rule(b, b"izer", 4, b"ize", 3, 0): return
        _rule(b, b"ator", 4, b"ate", 3, 0)
        return
    if c == 110:  # 'n'
        if _rule(b, b"ization", 7, b"ize", 3, 0): return
        _rule(b, b"ation", 5, b"ate", 3, 0)
        return
    if c == 109:  # 'm'
        _rule(b, b"alism", 5, b"al", 2, 0)
        return
    if c == 115:  # 's'
        if _rule(b, b"iveness", 7, b"ive", 3, 0): return
        if _rule(b, b"fulness", 7, b"ful", 3, 0): return
        _rule(b, b"ousness", 7, b"ous", 3, 0)
        return


cdef void _step3(Buf* b) noexcept:
    cdef Py_UCS4 c
    if b.n == 0:
        return
    c = b.w[b.n - 1]
    if c == 101:  # 'e'
        if _rule(b, b"icate", 5, b"ic", 2, 0): return
        if _rule(b, b"ative", 5, b"", 0, 0): return
        _rule(b, b"alize", 5, b"al", 2, 0)
        return
    if c == 105:  # 'i'
        _rule(b, b"iciti", 5, b"ic", 2, 0)
        return
    if c == 108:  # 'l'
        if _rule(b, b"ical", 4, b"ic", 2, 0): return
        _rule(b, b"ful", 3, b"", 0, 0)
        return
    if c == 115:  # 's'
        _rule(b, b"ness", 4, b"", 0, 0)
        return


cdef void _step4(Buf* b) noexcept:
    cdef Py_UCS4 c
    cdef Py_ssize_t k
    if b.n == 0:
        return
    c = b.w[b.n - 1]
    if c == 108:  # 'l'
        _rule(b, b"al", 2, b"", 0, 1)
        return
    if c == 101:  # 'e'
        if _rule(b, b"ance", 4, b"", 0, 1): return
        if _rule(b, b"ence", 4, b"", 0, 1): return
        if _rule(b, b"able", 4, b"", 0, 1): return
        if _rule(b, b"ible", 4, b"", 0, 1): return
        if _rule(b, b"ate", 3, b"", 0, 1): return
        if _rule(b, b"ive", 3, b"", 0, 1): return
        _rule(b, b"ize", 3, b"", 0, 1)
        return
    if c == 114:  # 'r'
        _rule(b, b"er", 2, b"", 0, 1)
        return
    if c == 99:   # 'c'
        _rule(b, b"ic", 2, b"", 0, 1)
        return
    if c == 116:  # 't'
        if _rule(b, b"ant", 3, b"", 0, 1): return
        if _rule(b, b"ement", 5, b"", 0, 1): return
        if _rule(b, b"ment", 4, b"", 0, 1): return
        _rule(b, b"ent", 3, b"", 0, 1)
        return
    if c == 110:  # 'n'
        if _ends(b, b"ion", 3):
            k = b.n - 3
            if _measure(b.w, k) > 1:
                c = b.w[k - 1]
                if c == 115 or c == 116:  # s t
                    b.n = k
        return
    if c == 117:  # 'u'
        _rule(b, b"ou", 2, b"", 0, 1)
        return
    if c == 109:  # 'm'
        _rule(b, b"ism", 3, b"", 0, 1)
        return
    if c == 105:  # 'i'
        _rule(b, b"iti", 3, b"", 0, 1)
        return
    if c == 115:  # 's'
        _rule(b, b"ous", 3, b"", 0, 1)
        return


cdef void _step5a(Buf* b) noexcept:
    cdef Py_ssize_t k, m
    if b.n == 0 or b.w[b.n - 1] != 101:  # 'e'
        return
    k = b.n - 1
    m = _measure(b.w, k)
    if m > 1:
        b.n = k
    elif m == 1 and not _ends_cvc(b.w, k, b.mode):
        b.n = k


cdef void _step5b(Buf* b) noexcept:
    if _ends(b, b"ll", 2) and _measure(b.w, b.n - 1) > 1:
        b.n -= 1


# ---------------------------------------------------------------------------
# public class
# ---------------------------------------------------------------------------

cdef class PorterStemmer:
    """
    A word stemmer based on the Porter stemming algorithm.

        Porter, M. "An algorithm for suffix stripping."
        Program 14.3 (1980): 130-137.
    """

    NLTK_EXTENSIONS = "NLTK_EXTENSIONS"
    MARTIN_EXTENSIONS = "MARTIN_EXTENSIONS"
    ORIGINAL_ALGORITHM = "ORIGINAL_ALGORITHM"

    cdef public object mode
    cdef public object vowels
    cdef dict _pool
    cdef int _mode

    def __init__(self, mode="NLTK_EXTENSIONS"):
        if mode not in (
            "NLTK_EXTENSIONS",
            "MARTIN_EXTENSIONS",
            "ORIGINAL_ALGORITHM",
        ):
            raise ValueError(
                "Mode must be one of PorterStemmer.NLTK_EXTENSIONS, "
                "PorterStemmer.MARTIN_EXTENSIONS, or "
                "PorterStemmer.ORIGINAL_ALGORITHM"
            )
        self.mode = mode
        if mode == "NLTK_EXTENSIONS":
            self._mode = M_NLTK
            self._pool = _build_pool()
        elif mode == "MARTIN_EXTENSIONS":
            self._mode = M_MARTIN
            self._pool = None
        else:
            self._mode = M_ORIG
            self._pool = None
        self.vowels = frozenset(["a", "e", "i", "o", "u"])

    @property
    def pool(self):
        if self._pool is None:
            raise AttributeError("pool")
        return self._pool

    def stem(self, word, to_lowercase=True):
        """
        :param to_lowercase: if `to_lowercase=True` the word always lowercase
        """
        cdef str s
        cdef object stem_obj, r
        cdef Py_ssize_t L, i, k, j
        cdef Py_UCS4 c
        cdef Py_UCS4 sbuf[STACK_N]
        cdef char cstack[STACK_N]
        cdef Py_UCS4* w = sbuf
        cdef char* cb = cstack
        cdef void* mem = NULL
        cdef Buf b

        stem_obj = word.lower() if to_lowercase else word

        if self._mode == M_NLTK:
            r = self._pool.get(stem_obj)
            if r is not None:
                return r

        if self._mode != M_ORIG and len(word) <= 2:
            return stem_obj

        if type(stem_obj) is str:
            s = <str>stem_obj
        else:
            s = "".join((stem_obj,))

        L = len(s)
        if L > STACK_N:
            mem = PyMem_Malloc(L * (sizeof(Py_UCS4) + sizeof(char)))
            if mem == NULL:
                raise MemoryError()
            w = <Py_UCS4*>mem
            cb = <char*>(w + L)
        try:
            i = 0
            for c in s:
                w[i] = c
                i += 1

            b.w = w
            b.n = L
            b.p = L
            b.mode = self._mode

            _step1a(&b)
            _step1b(&b)
            _step1c(&b)
            _step2(&b)
            _step3(&b)
            _step4(&b)
            _step5a(&b)
            _step5b(&b)

            if b.p >= b.n:
                if b.n == L:
                    return s
                return s[:b.n]
            k = b.n - b.p
            for j in range(k):
                cb[j] = <char>w[b.p + j]
            return s[:b.p] + PyUnicode_DecodeASCII(cb, k, NULL)
        finally:
            if mem != NULL:
                PyMem_Free(mem)

    def __repr__(self):
        return "<PorterStemmer>"
