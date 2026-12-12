"""python bench/eager-training.py [cpu|cuda]"""
import sys
import time

import torch
from torch import nn

torch.set_num_threads(1)
device = sys.argv[1] if len(sys.argv) > 1 else "cpu"


def train(net, x, y, steps):
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    for _ in range(steps):
        opt.zero_grad(set_to_none=False)
        loss = nn.functional.cross_entropy(net(x), y)
        loss.backward()
        opt.step()
    return loss.item()


def network(model):
    if model == "mlp":
        return nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8)
        )
    return nn.Sequential(
        nn.Conv2d(3, 16, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3),
        nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(32, 8)
    )


for model, shape, steps in [("mlp", (32, 64), 1000), ("conv", (32, 3, 24, 24), 250)]:
    torch.manual_seed(24)
    y = torch.randint(0, 8, (32,), device=device)
    x = torch.randn(shape, device=device)
    train(network(model).to(device), x, y, 25)
    for trial in range(1, 5):
        torch.manual_seed(1234)
        net = network(model).to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        loss = train(net, x, y, steps)
        elapsed = time.perf_counter() - start  # loss.item() synchronizes
        print(f"model={model} trial={trial} elapsed={elapsed:.3f} loss={loss:.12f}")
