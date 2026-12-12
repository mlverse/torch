"""python bench/eager.py [cpu|cuda]"""
import statistics
import sys
import time

import torch

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.set_num_threads(1)


def measure(label, op, n=10000):
    times = []
    for count in [200] + [n] * 5:
        start = time.perf_counter()
        for _ in range(count):
            op()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e6 / count)
    print(device, label, round(statistics.median(times[1:]), 3), "us")


x = torch.ones(16, 16, device=device)
w = torch.eye(16, device=device)
measure("relu", lambda: torch.relu(x))
measure("add", lambda: torch.add(x, x))
measure("method", lambda: x.relu())
measure("shape", lambda: x.shape)
measure("block", lambda: torch.relu(torch.add(torch.mm(x, w), x)))
measure("contiguous", lambda: x.is_contiguous())
measure("requires_grad", lambda: x.requires_grad)
