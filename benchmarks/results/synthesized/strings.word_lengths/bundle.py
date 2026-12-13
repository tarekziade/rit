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
