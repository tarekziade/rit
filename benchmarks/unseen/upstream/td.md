# Python improvements found by RiT

No function of the project itself has an active RiT optimisation to review.

## Improvements to propose upstream

Changes to libraries and the standard library, for their maintainers: RiT never writes them into an installed package. Run the library's own test suite on a change before proposing it.

3 hot functions of installed packages reviewed: 2 with a faster pure-Python version, 0 correct but not faster, 1 where only compilation helps, 0 without a correct suggestion. Model cost $0.31.

Each suggestion agreed with the original on every recorded input, on edge values and on Hypothesis-generated inputs (same result, same exception type, same effect on arguments), and was timed under CPython on the recorded inputs. That is testing, not proof: review each diff before applying it.

| function | Python speedup | native speedup | checked inputs |
|---|---|---|---|
| `Levenshtein._cycled` (textdistance/algorithms/edit_based.py:107) | **5.4×** | 28.6× (cython) | 12 recorded, 32 edge, 300 generated |
| `DamerauLevenshtein._pure_python_restricted` (textdistance/algorithms/edit_based.py:246) | **2.8×** | 34.8× (cython) | 12 recorded, 32 edge, 300 generated |

### `Levenshtein._cycled`: 5.4× in plain Python

`textdistance/algorithms/edit_based.py:107`. Timed on 12 recorded inputs: 0.15 ms → 0.0277 ms, 3.1×–7.3× per input. The native version RiT installed runs at 28.6×.

For plain `str` inputs with the default `_ident` test, this drops the per-cell `_ident` call, which built a set every time. It also trims the common prefix and suffix and runs Hyyrö/Myers bit-parallel Levenshtein using Python big ints. The work goes from O(m·n) interpreted cells, each with a function call and set allocation, to O(n) big-int operations on about m bits, while any other input or test function falls back to the original O(m·n) loop.

```diff
--- a/textdistance/algorithms/edit_based.py
+++ b/textdistance/algorithms/edit_based.py
@@ -1,23 +1,69 @@
-    def _cycled(self, s1: Sequence[T], s2: Sequence[T]) -> int:
-        """
-        source:
-        https://github.com/jamesturk/jellyfish/blob/master/jellyfish/_jellyfish.py#L18
-        """
+    def _cycled(self, s1, s2):
+        tf = self.test_func
+        if (
+            type(s1) is str
+            and type(s2) is str
+            and getattr(tf, "__qualname__", None) == "Base._ident"
+            and str(getattr(tf, "__module__", "")).endswith(".base")
+            and not hasattr(tf, "__self__")
+        ):
+            # Single-character str elements: _ident(a, b) is exactly a == b.
+            n1 = len(s1)
+            n2 = len(s2)
+            start = 0
+            lim = n1 if n1 < n2 else n2
+            while start < lim and s1[start] == s2[start]:
+                start += 1
+            e1, e2 = n1, n2
+            while e1 > start and e2 > start and s1[e1 - 1] == s2[e2 - 1]:
+                e1 -= 1
+                e2 -= 1
+            if e1 - start <= e2 - start:
+                p = s1[start:e1]
+                t = s2[start:e2]
+            else:
+                p = s2[start:e2]
+                t = s1[start:e1]
+            m = len(p)
+            if m == 0:
+                return len(t)
+            peq = {}
+            bit = 1
+            for ch in p:
+                peq[ch] = peq.get(ch, 0) | bit
+                bit <<= 1
+            full = bit - 1
+            high = 1 << (m - 1)
+            pv = full
+            mv = 0
+            score = m
+            get = peq.get
+            for ch in t:
+                eq = get(ch, 0)
+                xv = eq | mv
+                xh = (((eq & pv) + pv) ^ pv) | eq
+                ph = (mv | ~(xh | pv)) & full
+                mh = pv & xh
+                if ph & high:
+                    score += 1
+                elif mh & high:
+                    score -= 1
+                ph = (ph << 1) | 1
+                mh <<= 1
+                pv = (mh | ~(xv | ph)) & full
+                mv = ph & xv
+            return score
+
+        # Generic path: identical to the original semantics.
         rows = len(s1) + 1
         cols = len(s2) + 1
-        prev = None
-        cur: Any
-        if numpy:
-            cur = numpy.arange(cols)
-        else:
-            cur = range(cols)
-
+        cur = range(cols)
         for r in range(1, rows):
             prev, cur = cur, [r] + [0] * (cols - 1)
             for c in range(1, cols):
                 deletion = prev[c] + 1
                 insertion = cur[c - 1] + 1
-                dist = self.test_func(s1[r - 1], s2[c - 1])
+                dist = tf(s1[r - 1], s2[c - 1])
                 edit = prev[c - 1] + (not dist)
                 cur[c] = min(edit, deletion, insertion)
         return int(cur[-1])
```

### `DamerauLevenshtein._pure_python_restricted`: 2.8× in plain Python

`textdistance/algorithms/edit_based.py:246`. Timed on 12 recorded inputs: 0.313 ms → 0.111 ms, 2.4×–2.9× per input. The native version RiT installed runs at 34.8×.

The tuple-keyed dict matrix is now three rolling list rows. For `str` inputs with the default `_ident`, the per-cell `test_func` call, which builds a set every time, becomes a direct character `==`. Time stays O(n1·n2) but with a much smaller constant, and memory drops from O(n1·n2) to O(n2).

```diff
--- a/textdistance/algorithms/edit_based.py
+++ b/textdistance/algorithms/edit_based.py
@@ -1,36 +1,59 @@
-    def _pure_python_restricted(self, s1: Sequence[T], s2: Sequence[T]) -> int:
-        """
-        https://www.guyrutenberg.com/2008/12/15/damerau-levenshtein-distance-in-python/
-        """
-        d: dict[tuple[int, int], int] = {}
+    def _pure_python_restricted(self, s1, s2):
+        n1 = len(s1)
+        n2 = len(s2)
+        if n1 == 0:
+            return n2
+        if n2 == 0:
+            return n1
 
-        # matrix
-        for i in range(-1, len(s1) + 1):
-            d[i, -1] = i + 1
-        for j in range(-1, len(s2) + 1):
-            d[-1, j] = j + 1
+        tf = self.test_func
+        f = getattr(tf, '__func__', tf)
+        fast = (
+            type(s1) is str and type(s2) is str
+            and getattr(f, '__qualname__', None) == 'Base._ident'
+            and getattr(f, '__module__', None) == 'textdistance.algorithms.base'
+        )
+
+        # Row k index = column j + 1; column -1 holds the border value.
+        prev2 = list(range(n2 + 1))  # row i-2 (row -1 when i == 1)
+        prev = list(range(n2 + 1))   # row i-1 (row -1 when i == 0)
+
+        if fast:
+            # For single characters, _ident's set test is exactly ==.
+            p1 = None
+            for i, c1 in enumerate(s1):
+                cur = [i + 1] * (n2 + 1)
+                last = cur[0]
+                b_prev = None
+                for j, c2 in enumerate(s2):
+                    cost = 0 if c1 == c2 else 1
+                    v = prev[j + 1] + 1
+                    w = last + 1
+                    if w < v:
+                        v = w
+                    w = prev[j] + cost
+                    if w < v:
+                        v = w
+                    if i and j and c1 == b_prev and p1 == c2:
+                        w = prev2[j - 1] + cost
+                        if w < v:
+                            v = w
+                    cur[j + 1] = v
+                    last = v
+                    b_prev = c2
+                p1 = c1
+                prev2 = prev
+                prev = cur
+            return prev[n2]
 
         for i, cs1 in enumerate(s1):
+            cur = [i + 1] * (n2 + 1)
             for j, cs2 in enumerate(s2):
-                cost = int(not self.test_func(cs1, cs2))
-                # ^ 0 if equal, 1 otherwise
-
-                d[i, j] = min(
-                    d[i - 1, j] + 1,            # deletion
-                    d[i, j - 1] + 1,            # insertion
-                    d[i - 1, j - 1] + cost,     # substitution
-                )
-
-                # transposition
-                if not i or not j:
-                    continue
-                if not self.test_func(cs1, s2[j - 1]):
-                    continue
-                if not self.test_func(s1[i - 1], cs2):
-                    continue
-                d[i, j] = min(
-                    d[i, j],
-                    d[i - 2, j - 2] + cost,
-                )
-
-        return d[len(s1) - 1, len(s2) - 1]
+                cost = int(not tf(cs1, cs2))
+                v = min(prev[j + 1] + 1, cur[j] + 1, prev[j] + cost)
+                if i and j and tf(cs1, s2[j - 1]) and tf(s1[i - 1], cs2):
+                    v = min(v, prev2[j - 1] + cost)
+                cur[j + 1] = v
+            prev2 = prev
+            prev = cur
+        return prev[n2]
```

### No Python change suggested

- `SequenceMatcher.find_longest_match` (difflib.py): only compilation helps: The native version's only structural change replaces the `j2len` dicts with flat arrays indexed by `j - blo`, which is the same O(matches) algorithm, and in CPython list indexing with explicit resets is no cheaper than `dict.get` with fresh dicts, so the 3.9x comes from typed C loops and avoiding integer boxing.

## Upstream bottlenecks (third-party code)

Hot functions in installed packages and the standard library. `rit suggest` does not rewrite them (no model call, no patch against `.venv/` or `site-packages`): RiT's native hot-swapping serves them in place, and an algorithmic fix belongs upstream.

| function | file | Python self time | RiT |
|---|---|---|---|
| `JaroWinkler.__call__` | `textdistance/algorithms/edit_based.py` | 0.203 s (24%) | rejected: calls self._get_sequences(), an object or method outside this class's own methods (line 326) |
| `SequenceMatcher.find_longest_match` | `difflib.py` | 0.133 s (16%) | served natively by RiT (3.9×, cython) |
| `SequenceMatcher.__chain_b` | `difflib.py` | 0.078 s (9%) | rejected: mutates 'self', which may alias an argument or shared object (line 278) |
| `DamerauLevenshtein.__call__` | `textdistance/algorithms/edit_based.py` | 0.061 s (7%) | rejected: calls self._get_sequences(), an object or method outside this class's own methods (line 284) |
| `Levenshtein.__call__` | `textdistance/algorithms/edit_based.py` | 0.042 s (5%) | rejected: calls self._get_sequences(), an object or method outside this class's own methods (line 132) |
| `Base.quick_answer` | `textdistance/algorithms/base.py` | 0.041 s (5%) | rejected: uses *args/**kwargs |
| `LCSStr.__call__` | `textdistance/algorithms/sequence_based.py` | 0.036 s (4%) | rejected: uses *args/**kwargs |
| `LCSStr._standart` | `textdistance/algorithms/sequence_based.py` | 0.031 s (4%) | rejected: call to unsupported function '_SequenceMatcher' (line 110) |
| `Base._ident` | `textdistance/algorithms/base.py` | 0.024 s (3%) | rejected: uses *args/**kwargs |
| `Base._get_sequences` | `textdistance/algorithms/base.py` | 0.020 s (2%) | below threshold |
| `DamerauLevenshtein._pure_python_restricted` | `textdistance/algorithms/edit_based.py` | - | served natively by RiT (34.8×, cython) |
| `Levenshtein._cycled` | `textdistance/algorithms/edit_based.py` | - | served natively by RiT (28.6×, cython) |

