"""LCS length over token lists, called on short inputs (size tiers test)."""
import sys


def lcs_length(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def main():
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    words = "the a of to in and cat dog sat on mat ran far".split()
    total = 0
    for i in range(400):
        a = [words[(i * 7 + k * 3) % len(words)] for k in range((8 + i % 30) * scale)]
        b = [words[(i * 5 + k * 2) % len(words)] for k in range((10 + i % 25) * scale)]
        total += lcs_length(a, b)
    print(total)


if __name__ == "__main__":
    main()
