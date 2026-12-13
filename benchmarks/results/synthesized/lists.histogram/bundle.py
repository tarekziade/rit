def histogram(xs, bins, lo, hi):
    h = [0] * bins
    width = (hi - lo) / bins
    for x in xs:
        if lo <= x < hi:
            h[int((x - lo) / width)] += 1
    return h
