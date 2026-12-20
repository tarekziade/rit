"""A function that reads a cached property of their argument (the first read fills the cache)."""
from functools import cached_property


class Graph:
    def __init__(self, edges):
        self._edges = edges

    @cached_property
    def adj(self):
        d = {}
        for a, b in self._edges:
            d.setdefault(a, []).append(b)
            d.setdefault(b, []).append(a)
        return d


def degree_span(g, s):
    deg = dict.fromkeys(g.adj, 0)
    for v, ns in g.adj.items():
        deg[v] = len(ns) + s
    return (min(deg.values()), max(deg.values()))


if __name__ == "__main__":
    total = 0
    for i in range(400):
        g = Graph([(j, (j * 7 + i) % 50) for j in range(60)])
        lo, hi = degree_span(g, i)
        total += lo + hi
    print(total)
