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
