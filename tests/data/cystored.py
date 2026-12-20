"""A method that calls a function stored on the instance (``self.eq = eq or self._same``)."""
class Matcher:
    def __init__(self, eq=None):
        self.eq = eq or self._same

    @staticmethod
    def _same(*elements):
        return len(set(elements)) == 1

    def count(self, a, b):
        cur: list = [0] * len(b)
        n = 0
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if self.eq(x, y):
                    cur[j] += 1
                    n += i ^ j
        return n + sum(cur)


def main():
    m, ci = Matcher(), Matcher(lambda x, y: x.lower() == y.lower())
    words = ["alpha", "Beta", "gamma", "delta", "Alpha", "epsilon"] * 3
    total = 0
    for i in range(300):
        for w in words:
            total += m.count(w * (1 + i % 4), "alphabet")
    print(total, ci.count("AbC", "abc"), m.count("AbC", "abc"))


if __name__ == "__main__":
    main()
