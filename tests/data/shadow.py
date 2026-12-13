"""Used to demonstrate runtime deoptimisation: the native version (tests/manual_wrong)
is wrong for exactly one input that validation does not reach."""


def tri(n):
    total = 0
    for i in range(n):
        total += i
    return total


def main():
    xs = [tri(1000 + 7 * k) for k in range(300)]
    print(sum(xs), tri(77777))


main()
