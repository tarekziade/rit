def attention_mask(seqs):
    longest = max(len(s) for s in seqs)
    return [[1] * len(s) + [0] * (longest - len(s)) for s in seqs]
