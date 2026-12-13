"""List processing: moving averages, histogram, run-length encoding, de-duplication."""


def moving_average(xs, w):
    out = []
    s = 0.0
    for i, x in enumerate(xs):
        s += x
        if i >= w:
            s -= xs[i - w]
        if i >= w - 1:
            out.append(s / w)
    return out


def histogram(xs, bins, lo, hi):
    h = [0] * bins
    width = (hi - lo) / bins
    for x in xs:
        if lo <= x < hi:
            h[int((x - lo) / width)] += 1
    return h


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


def unique_in_order(xs):
    seen = []
    for x in xs:
        if x not in seen:
            seen.append(x)
    return seen


def main():
    xs = [((i * 7919) % 1000) / 10.0 for i in range(2000000)]
    ma = moving_average(xs, 50)
    h = histogram(xs, 20, 0.0, 100.0)
    runs = run_length([(i // 3) % 5 for i in range(2000000)])
    u = unique_in_order([(i * 31) % 3000 for i in range(60000)])
    print(round(sum(ma), 4), h[:5], len(runs), len(u), u[:5])


if __name__ == "__main__":
    main()
