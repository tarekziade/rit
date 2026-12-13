def bigram_counts(tokens):
    counts = {}
    for i in range(len(tokens) - 1):
        key = tokens[i] + " " + tokens[i + 1]
        counts[key] = counts.get(key, 0) + 1
    return counts
