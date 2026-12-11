"""Count ConvNeXtCNN parameters and time one CPU forward pass.

This script only builds the existing model and runs random input through it.
It does not read the genome, load a checkpoint, or start training.
"""
import time
from pathlib import Path

import torch

from Models.convnext_cnn import ConvNeXtCNN

BATCH = 1
SEQ_LEN = 2048
WARMUP = 3
REPEATS = 10
OUTPUT = Path("benchmark_output") / "convnext_cpu.csv"


def main():
    model = ConvNeXtCNN().eval()
    n_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(BATCH, 4, SEQ_LEN)

    with torch.no_grad():
        for _ in range(WARMUP):
            y = model(x)
        start = time.perf_counter()
        for _ in range(REPEATS):
            y = model(x)
        elapsed = time.perf_counter() - start

    ms = elapsed / REPEATS * 1000
    if y.shape != (BATCH, 512):
        raise RuntimeError(f"expected output {(BATCH, 512)}, got {tuple(y.shape)}")

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(
        "model,parameters,batch,sequence_length,cpu_ms_per_forward,output_shape\n"
        f"ConvNeXtCNN,{n_params},{BATCH},{SEQ_LEN},{ms:.4f},{tuple(y.shape)}\n"
    )
    print(f"parameters: {n_params:,}")
    print(f"output: {tuple(y.shape)}")
    print(f"CPU forward: {ms:.1f} ms for a batch of {BATCH}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
