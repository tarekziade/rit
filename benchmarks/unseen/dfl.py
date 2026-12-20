"""Line diffs with the standard library's difflib (code-review style)."""
import difflib
import random

random.seed(4)
vocab = [f"tok{i}" for i in range(60)]


def doc(n):
    return [" ".join(random.choices(vocab, k=6)) for _ in range(n)]


total = 0
ratio = 0.0
for k in range(500):
    a = doc(1500)
    b = list(a)
    for _ in range(150):
        b[random.randrange(len(b))] = " ".join(random.choices(vocab, k=6))
    sm = difflib.SequenceMatcher(None, a, b)
    ratio += sm.ratio()
    total += sum(1 for _ in difflib.unified_diff(a, b, lineterm=""))
print(total, round(ratio, 9))
