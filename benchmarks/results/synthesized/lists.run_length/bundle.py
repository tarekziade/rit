def run_length(xs):
    out = []
    i = 0
    n = len(xs)
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        out.append((xs[i], j - i))
        i = j
    return out
