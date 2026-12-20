def rit_impl(g, s):
    adj = g.adj
    cdef dict deg = dict.fromkeys(adj, 0)
    for v, ns in adj.items():
        deg[v] = len(ns) + s
    return (min(deg.values()), max(deg.values()))
