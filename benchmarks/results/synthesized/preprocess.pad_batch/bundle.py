def pad_batch(seqs, pad_id):
    longest = max(len(s) for s in seqs)
    out = []
    for s in seqs:
        out.append(s + [pad_id] * (longest - len(s)))
    return out
