"""Dictionary-heavy computation: n-gram counting and co-occurrence aggregation."""


def bigram_counts(tokens):
    counts = {}
    for i in range(len(tokens) - 1):
        key = tokens[i] + " " + tokens[i + 1]
        counts[key] = counts.get(key, 0) + 1
    return counts


def top_k(counts, k):
    items = sorted(counts.items(), key=None)
    best = []
    for word, c in items:
        best.append((c, word))
    best.sort(reverse=True)
    return [w for c, w in best[:k]]


def cooccurrence(ids, window):
    table = {}
    n = len(ids)
    for i in range(n):
        for j in range(i + 1, min(n, i + window + 1)):
            a, b = ids[i], ids[j]
            if a > b:
                a, b = b, a
            key = a * 100000 + b
            table[key] = table.get(key, 0) + 1
    return table


def main():
    vocab = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta", "iota", "kappa"]
    tokens = [vocab[(i * i + 3 * i) % len(vocab)] for i in range(1800000)]
    bc = bigram_counts(tokens)
    ids = [(i * 2654435761) % 997 for i in range(1200000)]
    co = cooccurrence(ids, 5)
    print(len(bc), sum(bc.values()), len(co), sum(co.values()), top_k(bc, 3))


if __name__ == "__main__":
    main()
