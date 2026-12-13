def count_inversions(xs):
    n = len(xs)
    inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            if xs[i] > xs[j]:
                inv += 1
    return inv
