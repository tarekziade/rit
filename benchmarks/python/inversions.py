"""Algorithmic slack: a quadratic inversion counter and pair counting (an optimizer may do better)."""


def count_inversions(xs):
    n = len(xs)
    inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            if xs[i] > xs[j]:
                inv += 1
    return inv


def pairs_with_sum(xs, target):
    count = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] + xs[j] == target:
                count += 1
    return count


def main():
    total = 0
    for seed in range(6):
        xs = [(i * 7919 + seed * 104729) % 2003 for i in range(3000)]
        total += count_inversions(xs) + pairs_with_sum(xs, 2003)
    print(total)


if __name__ == "__main__":
    main()
