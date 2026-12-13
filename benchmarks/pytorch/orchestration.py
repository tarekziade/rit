"""Python-heavy orchestration around tensor computation: a toy autoregressive decoder
with Python-side sampling bookkeeping (repetition penalty, n-gram blocking, stop checks)."""
import torch


def repetition_penalty(logits, history, penalty):
    out = list(logits)
    seen = {}
    for t in history:
        if t in seen:
            continue
        seen[t] = True
        v = out[t]
        out[t] = v / penalty if v > 0 else v * penalty
    return out


def banned_ngrams(history, n):
    banned = []
    if len(history) < n:
        return banned
    prefix = history[len(history) - n + 1:]
    for i in range(len(history) - n + 1):
        if history[i:i + n - 1] == prefix:
            banned.append(history[i + n - 1])
    return banned


def argmax_allowed(scores, banned):
    best, best_i = -1e30, 0
    for i, s in enumerate(scores):
        if s > best and i not in banned:
            best, best_i = s, i
    return best_i


def main():
    torch.manual_seed(0)
    vocab, dim = 512, 64
    emb = torch.nn.Embedding(vocab, dim)
    rnn = torch.nn.GRUCell(dim, dim)
    out = torch.nn.Linear(dim, vocab)
    checksum = 0
    with torch.inference_mode():
        for seq in range(12):
            h = torch.zeros(1, dim)
            tok = seq
            history = [tok]
            for _ in range(160):
                h = rnn(emb(torch.tensor([tok])), h)
                logits = out(h)[0].tolist()
                logits = repetition_penalty(logits, history, 1.3)
                tok = argmax_allowed(logits, banned_ngrams(history, 3))
                history.append(tok)
            checksum += sum(history)
    print(checksum)


if __name__ == "__main__":
    main()
