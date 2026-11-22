"""Synthetic grouped-query decode experiment. Run with python -m experiments.decode."""

import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F

from chat_attention import BLOCK_SIZE, block_extrema, decode


def median_ms(fn, repetitions, device):
    fn()
    timings = []
    for _ in range(repetitions):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
    return statistics.median(timings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("torch", "triton"), default="torch")
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--repetitions", type=int, default=20)
    args = p.parse_args()
    if min(args.length, args.budget, args.repetitions) < 1:
        p.error("length, budget and repetitions must be positive")
    device = "cuda" if args.backend == "triton" else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    rng = torch.Generator(device=device).manual_seed(2026)
    q = torch.randn(1, 8, 64, device=device, dtype=dtype, generator=rng)
    k = torch.randn(1, 2, args.length, 64, device=device, dtype=dtype, generator=rng)
    v = torch.randn(k.shape, device=device, dtype=dtype, generator=rng)
    extrema = block_extrema(k, args.length)

    def dense():
        return F.scaled_dot_product_attention(q[:, :, None], k, v, enable_gqa=True).squeeze(2)

    def routed():
        return decode(q, k, v, budget=args.budget, extrema=extrema, backend=args.backend)

    actual, routes = routed()
    reference, _ = decode(q, k, v, budget=args.budget, extrema=extrema)
    baseline = dense()
    print(json.dumps({
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "torch": torch.__version__,
        "backend": args.backend, "seed": 2026, "length": args.length, "budget": args.budget,
        "selected_blocks": routes.size(1),
        "total_blocks": (args.length + BLOCK_SIZE - 1) // BLOCK_SIZE,
        "same_route_max_abs_error": (actual.float() - reference.float()).abs().max().item(),
        "dense_output_cosine": F.cosine_similarity(actual.float(), baseline.float(), dim=-1).mean().item(),
        "dense_median_ms": median_ms(dense, args.repetitions, device),
        "routed_median_ms_cached_extrema": median_ms(routed, args.repetitions, device),
    }, indent=2))


if __name__ == "__main__":
    main()
