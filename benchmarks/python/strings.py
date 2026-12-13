"""String processing: tokenisation, normalisation and word statistics."""


def normalize(text):
    out = []
    for ch in text.lower():
        if ch.isalnum() or ch == " ":
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def word_lengths(text):
    counts = {}
    for word in normalize(text).split():
        n = len(word)
        counts[n] = counts.get(n, 0) + 1
    return counts


def caesar(text, shift):
    res = []
    for ch in text:
        if "a" <= ch <= "z":
            res.append(chr((ord(ch) - 97 + shift) % 26 + 97))
        elif "A" <= ch <= "Z":
            res.append(chr((ord(ch) - 65 + shift) % 26 + 65))
        else:
            res.append(ch)
    return "".join(res)


def main():
    base = ("The quick brown fox jumps over the lazy dog; pack my box with five dozen liquor jugs! "
            "Sphinx of black quartz, judge my vow. 1234 numbers & symbols... ")
    total = 0
    for i in range(2500):
        text = base * (20 + i % 7)
        stats = word_lengths(text)
        enc = caesar(text, i % 26)
        total += sum(k * v for k, v in stats.items()) + len(enc) + ord(enc[i % len(enc)])
    print(total)


if __name__ == "__main__":
    main()
