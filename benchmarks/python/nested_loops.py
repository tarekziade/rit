"""Nested numerical loops: list-of-lists matrix multiply and a 2D stencil."""


def matmul(a, b):
    n, m, p = len(a), len(b), len(b[0])
    out = []
    for i in range(n):
        row = []
        for j in range(p):
            s = 0.0
            for k in range(m):
                s += a[i][k] * b[k][j]
            row.append(s)
        out.append(row)
    return out


def blur(grid):
    h, w = len(grid), len(grid[0])
    out = [[0.0] * w for _ in range(h)]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            out[y][x] = (grid[y - 1][x] + grid[y + 1][x] + grid[y][x - 1] + grid[y][x + 1] + grid[y][x]) / 5.0
    return out


def main():
    n = 240
    a = [[(i * 7 + j * 3) % 11 / 10.0 for j in range(n)] for i in range(n)]
    b = [[(i * 5 + j) % 13 / 7.0 for j in range(n)] for i in range(n)]
    c = matmul(a, b)
    g = [[float((x * y) % 17) for x in range(400)] for y in range(400)]
    for _ in range(25):
        g = blur(g)
    print(round(sum(map(sum, c)), 6), round(sum(map(sum, g)), 6))


if __name__ == "__main__":
    main()
