"""Graph analytics with networkx's pure-Python algorithms."""
import networkx as nx

G = nx.connected_watts_strogatz_graph(2500, 8, 0.1, seed=1)
bc = nx.betweenness_centrality(G, k=500, seed=2)
cl = nx.clustering(G)
tri = sum(nx.triangles(G).values()) // 3
sp = dict(nx.all_pairs_shortest_path_length(G, cutoff=4))
core = nx.core_number(G)
print(round(sum(bc.values()), 9), round(sum(cl.values()), 9), tri,
      sum(len(v) for v in sp.values()), max(core.values()))
