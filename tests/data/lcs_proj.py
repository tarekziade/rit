"""A table-building function whose main caller reads one cell (call-site projection test)."""
import sys


def lcs_table(ref, can):
    rows, cols = len(ref), len(can)
    t = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            if ref[i - 1] == can[j - 1]:
                t[i][j] = t[i - 1][j - 1] + 1
            else:
                t[i][j] = max(t[i - 1][j], t[i][j - 1])
    return t


def score(ref, can):
    if not ref or not can:
        return 0.0
    table = lcs_table(ref, can)
    n = table[-1][-1]
    return n / len(can)


def width(ref, can):
    return len(lcs_table(ref, can)[0])  # uses the whole row: not a projection to an int


def main():
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    words = "the a of to in and cat dog sat on mat ran far".split()
    total = 0.0
    for i in range(300):
        a = [words[(i * 7 + k * 3) % len(words)] for k in range((8 + i % 30) * scale)]
        b = [words[(i * 5 + k * 2) % len(words)] for k in range((10 + i % 25) * scale)]
        total += score(a, b) + width(a, b)
    print(round(total, 9))


if __name__ == "__main__":
    main()
