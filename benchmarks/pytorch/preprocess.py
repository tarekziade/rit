"""CPU-bound Python preprocessing feeding a small model (data-collator style)."""
import torch


def build_vocab(texts):
    vocab = {"<pad>": 0, "<unk>": 1}
    for t in texts:
        for w in t.lower().split():
            if w not in vocab:
                vocab[w] = len(vocab)
    return vocab


def encode(text, vocab, max_len):
    ids = []
    for w in text.lower().split():
        ids.append(vocab.get(w, 1))
        if len(ids) == max_len:
            break
    return ids


def pad_batch(seqs, pad_id):
    longest = max(len(s) for s in seqs)
    out = []
    for s in seqs:
        out.append(s + [pad_id] * (longest - len(s)))
    return out


def attention_mask(seqs):
    longest = max(len(s) for s in seqs)
    return [[1] * len(s) + [0] * (longest - len(s)) for s in seqs]


def main():
    torch.manual_seed(0)
    words = ["model", "token", "batch", "gradient", "layer", "attention", "vector", "python", "rust", "data"]
    texts = [" ".join(words[(i * j + j) % len(words)] for j in range(5 + i % 40)) for i in range(4000)]
    vocab = build_vocab(texts)
    emb = torch.nn.Embedding(len(vocab), 32)
    head = torch.nn.Linear(32, 4)
    total = 0.0
    with torch.inference_mode():
        for epoch in range(6):
            for b in range(0, len(texts), 64):
                seqs = [encode(t, vocab, 48) for t in texts[b:b + 64]]
                ids = torch.tensor(pad_batch(seqs, 0))
                mask = torch.tensor(attention_mask(seqs), dtype=torch.float32)
                pooled = (emb(ids) * mask[..., None]).sum(1)
                total += float(head(pooled).sum())
    print(round(total, 3))


if __name__ == "__main__":
    main()
