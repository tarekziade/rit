# Python improvements found by RiT

No function of the project itself has an active RiT optimisation to review.

## Improvements to propose upstream

Changes to libraries and the standard library, for their maintainers: RiT never writes them into an installed package. Run the library's own test suite on a change before proposing it.

1 hot functions of installed packages reviewed: 1 with a faster pure-Python version, 0 correct but not faster, 0 where only compilation helps, 0 without a correct suggestion. Model cost $0.07.

Each suggestion agreed with the original on every recorded input, on edge values and on Hypothesis-generated inputs (same result, same exception type, same effect on arguments), and was timed under CPython on the recorded inputs. That is testing, not proof: review each diff before applying it.

| function | Python speedup | native speedup | checked inputs |
|---|---|---|---|
| `_single_source_shortest_path_basic` (networkx/algorithms/centrality/betweenness.py:402) | **1.6×** | 2.2× (cython) | 12 recorded, 20 edge, 300 generated |

### `_single_source_shortest_path_basic`: 1.6× in plain Python

`networkx/algorithms/centrality/betweenness.py:402`. Timed on 12 recorded inputs: 19.4 ms → 12.3 ms, 1.5×–1.8× per input. The native version RiT installed runs at 2.2×.

For exact core graph types, the new version iterates the raw `_adj` dicts. This skips the per-node `G[v]` call chain (`__getitem__` → `adj` → `AdjacencyView.__getitem__` → a new `AtlasView` → `__iter__`). It also replaces the `in D` check plus `D[w]` with a single `D.get` per edge, and uses `S` as the queue instead of a separate deque. Complexity stays O(V+E), but the constant work per node and per edge drops noticeably under CPython. Subclasses, graph views and missing source nodes behave exactly as in the original, including the same exceptions.

```diff
--- a/networkx/algorithms/centrality/betweenness.py
+++ b/networkx/algorithms/centrality/betweenness.py
@@ -7,6 +7,35 @@
     D = {}
     sigma[s] = 1.0
     D[s] = 0
+
+    adj = None
+    if type(G) in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
+        # The original's first G[s] fills G's cached `adj` property and raises
+        # KeyError for a missing s. Calling it here keeps both behaviours.
+        G[s]
+        a = G._adj
+        if type(a) is dict:
+            adj = a
+
+    if adj is not None:
+        S.append(s)
+        D_get = D.get
+        # S doubles as the BFS queue. The list iterator picks up appended items.
+        for v in S:
+            Dv1 = D[v] + 1
+            sigmav = sigma[v]
+            for w in adj[v]:
+                dw = D_get(w)
+                if dw is None:
+                    S.append(w)
+                    D[w] = Dv1
+                    sigma[w] += sigmav
+                    P[w].append(v)
+                elif dw == Dv1:
+                    sigma[w] += sigmav
+                    P[w].append(v)
+        return S, P, sigma, D
+
     Q = deque([s])
     while Q:  # use BFS to find shortest paths
         v = Q.popleft()
```

## Upstream bottlenecks (third-party code)

Hot functions in installed packages and the standard library. `rit suggest` does not rewrite them (no model call, no patch against `.venv/` or `site-packages`): RiT's native hot-swapping serves them in place, and an algorithmic fix belongs upstream.

| function | file | Python self time | RiT |
|---|---|---|---|
| `betweenness_centrality` | `networkx/algorithms/centrality/betweenness.py` | 0.503 s (39%) | rejected: decorated function or method |
| `_accumulate_basic` | `networkx/algorithms/centrality/betweenness.py` | 0.317 s (25%) | rejected: mutates 'S', which may alias an argument or shared object (line 464) |
| `_single_shortest_path_length` | `networkx/algorithms/shortest_paths/unweighted.py` | 0.169 s (13%) | rejected: no runtime information recorded |
| `single_source_shortest_path_length` | `networkx/algorithms/shortest_paths/unweighted.py` | 0.059 s (5%) | rejected: decorated function or method |
| `watts_strogatz_graph` | `networkx/generators/random_graphs.py` | 0.030 s (2%) | rejected: decorated function or method |
| `_dispatchable._call_if_no_backends_installed` | `networkx/utils/backends.py` | 0.014 s (1%) | rejected: uses *args/**kwargs |
| `_single_source_shortest_path_basic` | `networkx/algorithms/centrality/betweenness.py` | - | served natively by RiT (2.2×, cython) |

