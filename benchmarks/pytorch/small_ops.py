"""Repeated small tensor operations: time is in PyTorch's native dispatcher, not in Python logic."""
import torch


def step(x, w):
    return torch.tanh(x @ w + 0.1) * 0.9 + x * 0.1


def main():
    torch.manual_seed(0)
    x = torch.randn(8, 8)
    w = torch.randn(8, 8) * 0.1
    for _ in range(60000):
        x = step(x, w)
    print(round(float(x.sum()), 4))


if __name__ == "__main__":
    main()
