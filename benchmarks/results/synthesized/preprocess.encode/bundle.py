def encode(text, vocab, max_len):
    ids = []
    for w in text.lower().split():
        ids.append(vocab.get(w, 1))
        if len(ids) == max_len:
            break
    return ids
