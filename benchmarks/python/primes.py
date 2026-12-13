"""An ordinary Python program with a CPU-bound pure-Python hotspot."""
import sys


def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def count_primes(limit):
    count = 0
    for k in range(limit):
        if is_prime(k):
            count += 1
    return count


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
    total = 0
    for chunk in range(5):
        total += count_primes(limit + chunk)
    print(f"primes below {limit}..{limit + 4}: {total}")


if __name__ == "__main__":
    main()
