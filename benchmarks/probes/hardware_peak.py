"""Ascend950PR measured roofline points used by the Nemotron notes.

Method: large tensors, 5 warm-up + 20 timed iterations, ``torch.npu.synchronize``
on both sides.  Copy counts read+write bytes; matmul counts ``2*M*N*K``.
These are measured ceilings on this card, not vendor peak specs.
"""

import time

import torch


def _bench(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / n


def main():
    torch.npu.set_device(0)
    m = n = k = 8192
    a = torch.randn(m, k, device="npu", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="npu", dtype=torch.bfloat16)
    t = _bench(lambda: torch.matmul(a, b))
    print(f"bf16 matmul: {2 * m * n * k / t / 1e12:.2f} TFLOPS")

    a32 = torch.randn(4096, 4096, device="npu", dtype=torch.float32)
    b32 = torch.randn(4096, 4096, device="npu", dtype=torch.float32)
    t = _bench(lambda: torch.matmul(a32, b32))
    print(f"fp32 matmul: {2 * 4096**3 / t / 1e12:.2f} TFLOPS")

    elems = 512 * 1024 * 1024 // 2  # 512 MB bf16
    x = torch.randn(elems, device="npu", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    t = _bench(lambda: y.copy_(x))
    print(f"hbm copy: {2 * elems * 2 / t / 1e12:.3f} TB/s")


if __name__ == "__main__":
    main()
