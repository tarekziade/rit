"""Functions whose native versions exercise rit_runtime's Python-semantics helpers."""


def int_ops(a, b):
    return (a // b, a % b, a * b + a - b, -a)


def float_ops(x, y):
    return (x % y, x // y, x / y, str(x), round(x))


def fsum(xs):
    return sum(xs)


def words(s):
    return (s.split(), s.strip(), s.isspace())


def lookup(words, vocab):
    return [vocab.get(w, -1) for w in words]


def main():
    acc = []
    for i in range(1, 400):
        acc.append(int_ops(i * 37 - 5000, (i % 17) - 8 or 3))
        acc.append(float_ops(i * 0.37 - 50.0, (i % 7) - 3.5))
        acc.append(fsum([0.1 * k for k in range(i % 50 + 1)]))
        acc.append(words("  hello\tworld  " * (i % 4) + " x"))
        acc.append(lookup(["a", "b", "zz", "c"] * (i % 5), {"a": 1, "b": 2, "c": i}))
    print(len(acc), acc[5], acc[-1])


main()
