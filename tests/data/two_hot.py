"""Two independent hotspots of different weight (re-profiling rounds test)."""


def collatz_steps(n):
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


def digit_sum(n):
    s = 0
    while n:
        s += n % 10
        n //= 10
    return s


def main():
    total = 0
    for i in range(1, 20000):
        total += collatz_steps(i)
    for i in range(1, 20000):
        total += digit_sum(i ** 4)
    print(total)


if __name__ == "__main__":
    main()
