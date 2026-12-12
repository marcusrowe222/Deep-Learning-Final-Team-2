
"""Compare CPU inference efficiency of the two CNN architectures.

Uses synthetic DNA inputs, not real genomic data.
No training is performed.
"""

import csv
import os
import statistics
import time

import torch

from Models.convnext_cnn import ConvNeXtCNN
from Models.lightweight_cnn import LightweightCNN


BATCH_SIZE = 8
WARMUP_RUNS = 5
BENCHMARK_RUNS = 20
OUTPUT_DIR = "analysis_output"


def benchmark(name, model, x):
    model = model.cpu().eval()

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    parameter_mb = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / (1024 ** 2)

    timings = []

    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(x)

        for _ in range(BENCHMARK_RUNS):
            start = time.perf_counter()
            y = model(x)
            elapsed = time.perf_counter() - start
            timings.append(elapsed)

    assert y.shape == (BATCH_SIZE, 512)
    assert torch.isfinite(y).all()
    assert (y > 0).all()

    mean_seconds = statistics.mean(timings)

    result = {
        "model": name,
        "trainable_parameters": parameters,
        "parameter_memory_mib": parameter_mb,
        "mean_batch_latency_ms": mean_seconds * 1000,
        "median_batch_latency_ms": statistics.median(timings) * 1000,
        "latency_sd_ms": statistics.stdev(timings) * 1000,
        "sequences_per_second": BATCH_SIZE / mean_seconds,
    }

    print(f"\n{name}")
    for key, value in result.items():
        if key != "model":
            print(f"  {key}: {value:,.4f}")

    return result


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)

    # Generate synthetic one-hot DNA sequences.
    bases = torch.randint(0, 4, (BATCH_SIZE, 2048))
    x = torch.nn.functional.one_hot(
        bases, num_classes=4
    ).permute(0, 2, 1).float().contiguous()

    print("Device: CPU")
    print("CPU threads:", torch.get_num_threads())
    print("Input shape:", x.shape)
    print("Warmup runs:", WARMUP_RUNS)
    print("Benchmark runs:", BENCHMARK_RUNS)

    original = benchmark(
        "ConvNeXtCNN", ConvNeXtCNN(), x
    )

    lightweight = benchmark(
        "LightweightCNN", LightweightCNN(), x
    )

    speedup = (
        original["mean_batch_latency_ms"]
        / lightweight["mean_batch_latency_ms"]
    )

    reduction = 100 * (
        1 - lightweight["trainable_parameters"]
        / original["trainable_parameters"]
    )

    print(f"\nParameter reduction: {reduction:.2f}%")
    print(f"CPU inference speedup: {speedup:.2f}x")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    path = os.path.join(
        OUTPUT_DIR, "architecture_benchmark.csv"
    )

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(original.keys())
        )
        writer.writeheader()
        writer.writerows([original, lightweight])

    print(f"\nBenchmark results saved to: {path}")


if __name__ == "__main__":
    main()
