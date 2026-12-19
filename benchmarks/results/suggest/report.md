# Python improvements found by RiT

13 hot functions reviewed: 7 with a faster pure-Python version, 3 correct but not faster, 3 where only compilation helps, 0 without a correct suggestion. Model cost $0.59.

Each suggestion agreed with the original on every recorded input, on edge values and on Hypothesis-generated inputs (same result, same exception type, same effect on arguments), and was timed under CPython on the recorded inputs. That is testing, not proof: review each diff before applying it.

| function | Python speedup | native speedup | checked inputs |
|---|---|---|---|
| `count_primes` (primes.py:18) | **1012.8×** | 3624.8× (optimized) | 5 recorded, 14 edge, 79 generated |
| `pairs_with_sum` (inversions.py:14) | **647.7×** | 9297.7× (optimized) | 6 recorded, 26 edge, 300 generated |
| `unique_in_order` (lists.py:38) | **434.9×** | 1549.5× (optimized) | 1 recorded, 6 edge, 300 generated |
| `count_inversions` (inversions.py:4) | **129.4×** | 2932.9× (optimized) | 6 recorded, 6 edge, 300 generated |
| `caesar` (strings.py:22) | **49.6×** | 170.2× (optimized) | 24 recorded, 36 edge, 300 generated |
| `word_lengths` (strings.py:14) | **4.9×** | 45.3× (optimized) | 24 recorded, 16 edge, 300 generated |
| `blur` (nested_loops.py:18) | **1.4×** | 7.8× (literal) | 24 recorded, 6 edge, 300 generated |

## `count_primes`: 1012.8× in plain Python

`benchmarks/python/primes.py:18`. Timed on 5 recorded inputs: 1.39e+03 ms → 1.38 ms, 857.2×–1179.4× per input. The native version RiT installed runs at 3624.8×.

This replaces per-number trial division with an odds-only Sieve of Eratosthenes. The cross-off loops run as C-level bytearray slice assignments, and the final count uses `bytearray.count`. Complexity drops from O(n·√n / log n) to O(n log log n), with nearly all of the work done inside C builtins.

```diff
--- a/primes.py
+++ b/primes.py
@@ -1,6 +1,15 @@
+from math import isqrt
+
 def count_primes(limit):
-    count = 0
-    for k in range(limit):
-        if is_prime(k):
-            count += 1
-    return count
+    n = range(limit).stop  # same argument validation/exceptions as the original's range(limit)
+    if n <= 2:
+        return 0
+    size = n // 2  # index i represents odd number 2*i + 1, covering all odds < n
+    sieve = bytearray([1]) * size
+    sieve[0] = 0  # 1 is not prime
+    for i in range(1, (isqrt(n - 1) - 1) // 2 + 1):
+        if sieve[i]:
+            p = 2 * i + 1
+            start = (p * p) // 2
+            sieve[start::p] = bytes(len(range(start, size, p)))
+    return sieve.count(1) + 1  # +1 for the prime 2
```

## `pairs_with_sum`: 647.7× in plain Python

`benchmarks/python/inversions.py:14`. Timed on 6 recorded inputs: 712 ms → 1.1 ms, 526.6×–778.1× per input. The native version RiT installed runs at 9297.7×.

The fast path handles lists and tuples whose elements are all exact `int` or `bool` and whose target is an `int`. It counts values with the C-implemented `Counter`, then pairs each distinct value `v` with its complement `target - v`. For any other input (floats, NaN, strings, int subclasses, custom sequences), it falls back to the original loop, which keeps the original results and exceptions. Complexity drops from O(n²) to O(n), which here means about 3,000 C-level operations per call instead of about 4.5 million interpreted additions.

```diff
--- a/inversions.py
+++ b/inversions.py
@@ -1,7 +1,29 @@
-def pairs_with_sum(xs, target):
+from collections import Counter
+
+def _pairs_with_sum_slow(xs, target):
     count = 0
     for i in range(len(xs)):
         for j in range(i + 1, len(xs)):
             if xs[i] + xs[j] == target:
                 count += 1
     return count
+
+def pairs_with_sum(xs, target):
+    n = len(xs)
+    if n < 2:
+        return 0
+    if (type(xs) in (list, tuple)
+            and type(target) in (int, bool)
+            and set(map(type, xs)) <= {int, bool}):
+        counts = Counter(xs)
+        total = 0
+        for v, c in counts.items():
+            w = target - v
+            if w > v:
+                k = counts.get(w)
+                if k:
+                    total += c * k
+            elif w == v:
+                total += c * (c - 1) // 2
+        return total
+    return _pairs_with_sum_slow(xs, target)
```

## `unique_in_order`: 434.9× in plain Python

`benchmarks/python/lists.py:38`. Timed on 1 recorded inputs: 279 ms → 0.642 ms. The native version RiT installed runs at 1549.5×.

The native code is fast mainly because it replaces the linear `x not in seen` list scan with a constant-time lookup, and the Python version does the same thing with a `set`. A side list keeps unhashable elements with the original equality-scan behavior, so the output is the same, in the same first-occurrence order. This takes the function from O(n·k) to O(n) expected time, where k is the number of distinct values (about 3000 here against n = 60000).

```diff
--- a/lists.py
+++ b/lists.py
@@ -1,6 +1,23 @@
 def unique_in_order(xs):
     seen = []
+    seen_set = set()
+    unhashable = []
+    append = seen.append
+    add = seen_set.add
     for x in xs:
-        if x not in seen:
-            seen.append(x)
+        try:
+            if x in seen_set:
+                continue
+        except TypeError:
+            # Unhashable: compare against everything kept so far, like the original.
+            if x not in seen:
+                append(x)
+                unhashable.append(x)
+            continue
+        # x is hashable and not in the set. It could still equal an earlier
+        # unhashable item, so check those too.
+        if unhashable and x in unhashable:
+            continue
+        add(x)
+        append(x)
     return seen
```

## `count_inversions`: 129.4× in plain Python

`benchmarks/python/inversions.py:4`. Timed on 6 recorded inputs: 761 ms → 5.89 ms, 96.5×–144.4× per input. The native version RiT installed runs at 2932.9×.

The quadratic pairwise comparison becomes a divide-and-conquer count. Each half is sorted, cross-inversions are counted with C-level `bisect_right`, and the halves are merged with `list.sort`. This takes the cost from O(n²) Python-level comparisons to O(n log² n), with most of the work inside C builtins. Inputs that are not plain lists or tuples of ints and non-NaN floats fall back to the original loop, so NaN, mixed or incomparable types, exceptions and custom comparison behaviour stay exactly the same, and the input is never mutated.

```diff
--- a/inversions.py
+++ b/inversions.py
@@ -1,4 +1,29 @@
-def count_inversions(xs):
+from bisect import bisect_right
+
+
+def _sort_count(a):
+    n = len(a)
+    if n <= 64:
+        s = []
+        c = 0
+        for x in a:
+            k = bisect_right(s, x)
+            c += len(s) - k
+            s.insert(k, x)
+        return s, c
+    mid = n // 2
+    left, cl = _sort_count(a[:mid])
+    right, cr = _sort_count(a[mid:])
+    c = cl + cr
+    nl = len(left)
+    for r in right:
+        c += nl - bisect_right(left, r)
+    merged = left + right
+    merged.sort()  # Timsort merges the two sorted runs in linear time
+    return merged, c
+
+
+def _count_slow(xs):
     n = len(xs)
     inv = 0
     for i in range(n):
@@ -6,3 +31,20 @@
             if xs[i] > xs[j]:
                 inv += 1
     return inv
+
+
+def count_inversions(xs):
+    n = len(xs)
+    if n < 2:
+        return 0
+    if type(xs) is not list and type(xs) is not tuple:
+        return _count_slow(xs)
+    for x in xs:
+        t = type(x)
+        if t is int:
+            continue
+        if t is float and x == x:
+            continue
+        # NaN, bool, str, custom objects, etc.: keep exact original semantics
+        return _count_slow(xs)
+    return _sort_count(list(xs))[1]
```

## `caesar`: 49.6× in plain Python

`benchmarks/python/strings.py:22`. Timed on 12 recorded inputs: 1.91 ms → 0.0385 ms, 41.4×–53.8× per input. The native version RiT installed runs at 170.2×.

The per-character Python loop is replaced with a 52-entry translation table built once per call and applied by the C-implemented `str.translate`, which is the same idea as the native byte table. Both versions are O(n) in the text length. The new one does O(1) Python-level work plus a C loop instead of O(n) interpreted iterations, each with comparisons, `ord`/`chr`, and `append`. Inputs outside the fast path, such as non-str iterables or non-int shifts that would raise `TypeError` only when a letter is present, go through the original code unchanged.

```diff
--- a/strings.py
+++ b/strings.py
@@ -1,4 +1,4 @@
-def caesar(text, shift):
+def _caesar_slow(text, shift):
     res = []
     for ch in text:
         if "a" <= ch <= "z":
@@ -8,3 +8,19 @@
         else:
             res.append(ch)
     return "".join(res)
+
+
+def caesar(text, shift):
+    # Fast path only for exact str text and exact int/bool shift. Anything else
+    # (lists of chars, floats, Decimals, custom numerics) keeps the original
+    # semantics and exception behaviour.
+    if not isinstance(text, str) or type(shift) not in (int, bool):
+        return _caesar_slow(text, shift)
+    s = shift % 26  # same floor-mod result as the per-char expression
+    lower = "abcdefghijklmnopqrstuvwxyz"
+    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
+    table = str.maketrans(
+        lower + upper,
+        lower[s:] + lower[:s] + upper[s:] + upper[:s],
+    )
+    return str(text).translate(table)
```

## `word_lengths`: 4.9× in plain Python

`benchmarks/python/strings.py:14`. Timed on 7 recorded inputs: 0.69 ms → 0.141 ms, 3.6×–6.3× per input. The native version RiT installed runs at 45.3×.

On ASCII input, the per-character Python loop and the list append for each character are replaced by `bytes.translate`, `bytes.split` and `Counter`'s C counting loop. The result dict keeps the original's first-occurrence key order. The work stays O(n) before and after, but nearly all of it now runs in C-implemented builtins instead of interpreted bytecode. Non-ASCII input and non-`str` input fall back to the original code, so their results and exceptions are unchanged.

```diff
--- a/strings.py
+++ b/strings.py
@@ -1,6 +1,32 @@
-def word_lengths(text):
+from collections import Counter
+
+# Immutable lookup table: ASCII letters and digits map to themselves, every other byte maps to b" ".
+_KEEP = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
+_TABLE = bytes(b if b in _KEEP else 0x20 for b in range(256))
+
+
+def normalize(text):
+    out = []
+    for ch in text.lower():
+        if ch.isalnum() or ch == " ":
+            out.append(ch)
+        else:
+            out.append(" ")
+    return "".join(out)
+
+
+def _word_lengths_slow(text):
     counts = {}
     for word in normalize(text).split():
         n = len(word)
         counts[n] = counts.get(n, 0) + 1
     return counts
+
+
+def word_lengths(text):
+    if type(text) is not str or not text.isascii():
+        return _word_lengths_slow(text)
+    # For ASCII input, lower() keeps lengths and isalnum() is exactly [A-Za-z0-9],
+    # so words are maximal runs of ASCII alphanumerics.
+    words = text.encode("ascii").translate(_TABLE).split()
+    return dict(Counter(map(len, words)))
```

## `blur`: 1.4× in plain Python

`benchmarks/python/nested_loops.py:18`. Timed on 12 recorded inputs: 131 ms → 95.6 ms, 1.0×–1.8× per input. The native version RiT installed runs at 7.8×.

Each row's neighbouring rows are now fetched once, and the inner loop runs as a list comprehension over `zip` of pre-sliced lists. This drops about 10 subscript operations per cell and keeps the same left-to-right addition order. Rows that are shorter than `w` or are not lists fall back to the original loop, so the same exceptions are raised. Complexity is O(h·w) both before and after; only the constant factor improves.

```diff
--- a/nested_loops.py
+++ b/nested_loops.py
@@ -1,7 +1,26 @@
 def blur(grid):
     h, w = len(grid), len(grid[0])
     out = [[0.0] * w for _ in range(h)]
+    if h < 3 or w < 3:
+        return out
+
+    def _slow_row(y):
+        row = out[y]
+        for x in range(1, w - 1):
+            row[x] = (grid[y - 1][x] + grid[y + 1][x] + grid[y][x - 1] + grid[y][x + 1] + grid[y][x]) / 5.0
+
+    wm1 = w - 1
+    wm2 = w - 2
     for y in range(1, h - 1):
-        for x in range(1, w - 1):
-            out[y][x] = (grid[y - 1][x] + grid[y + 1][x] + grid[y][x - 1] + grid[y][x + 1] + grid[y][x]) / 5.0
+        up = grid[y - 1]
+        mid = grid[y]
+        down = grid[y + 1]
+        if (type(up) is list and type(mid) is list and type(down) is list
+                and len(up) >= w and len(mid) >= w and len(down) >= w):
+            out[y][1:wm1] = [
+                (a + b + c + d + e) / 5.0
+                for a, b, c, d, e in zip(up[1:wm1], down[1:wm1], mid[0:wm2], mid[2:w], mid[1:wm1])
+            ]
+        else:
+            _slow_row(y)
     return out
```

## No Python change suggested

- `bigram_counts` (dicts.py): only compilation helps: The Rust version runs the same O(n) loop with the same single hash-map counter, so its 2.8x speedup comes only from compiled execution (it reuses one key buffer, uses unboxed strings and has no interpreter dispatch), not from any algorithmic or data-structure change that Python could adopt.
- `cooccurrence` (dicts.py): correct, but only 0.96× under CPython
- `histogram` (lists.py): only compilation helps: The native version uses the same single O(n) pass with the same per-element arithmetic and bounds checks, so its speedup comes only from compiled, unboxed float loops and gives no algorithmic or data-structure change to bring back into Python.
- `matmul` (nested_loops.py): correct, but only 0.92× under CPython
- `moving_average` (lists.py): correct, but only 0.71× under CPython
- `run_length` (lists.py): only compilation helps: the Rust version runs the same O(n) two-pointer scan, and hoisting `xs[i]` into a local is trivial, so its 3.2x comes from compiling the loop over unboxed `i64` values, not from an algorithm or data-structure change.
