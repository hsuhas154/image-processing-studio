"""Measure when the FFT beats direct and separable correlation, as the kernel grows.

Times ``ipstudio.spatial.convolution.correlate`` on one band with each method:

* non-separable kernels (a disc, ``k x k``): direct versus FFT;
* separable kernels (a Gaussian of growing sigma): separable versus FFT.

Prints a table and the crossover, in passes over the image per ``log2(pixels)``, which is the
quantity ``FFT_PASSES_FACTOR`` in the convolution module encodes. Example::

    python scripts/benchmark_convolution.py --size 1024
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ipstudio.spatial.convolution import correlate
from ipstudio.spatial.filters import gaussian_kernel


def best_time(image: np.ndarray, kernel: np.ndarray, method: str, repeats: int) -> float:
    """Fastest of ``repeats`` correlations of ``image`` with ``kernel``, in seconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        correlate(image, kernel, method=method)
        times.append(time.perf_counter() - start)
    return min(times)


def disc(size: int) -> np.ndarray:
    """Return a normalized disc kernel (not separable)."""
    r = size // 2
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    kernel = (x * x + y * y <= r * r).astype(np.float64)
    return kernel / kernel.sum()


def compare(image, kernels, slow: str, passes_of, label) -> int | None:
    """Print one table (``slow`` method versus FFT); return the passes where the FFT wins."""
    print(f"{label:>10s} {'passes':>7s} {slow + ' s':>12s} {'fft s':>8s} {'faster':>9s}")
    crossover = None
    for name, kernel in kernels:
        slow_time = best_time(image, kernel, slow, ARGS.repeats)
        fft_time = best_time(image, kernel, "fft", ARGS.repeats)
        passes = passes_of(kernel)
        faster = "fft" if fft_time < slow_time else slow
        if crossover is None and fft_time < slow_time:
            crossover = passes
        print(f"{name:>10s} {passes:>7d} {slow_time:12.3f} {fft_time:8.3f} {faster:>9s}")
    return crossover


def main() -> None:
    image = np.random.default_rng(0).normal(size=(ARGS.size, ARGS.size))
    log_pixels = np.log2(image.size)
    print(
        f"Image {ARGS.size} x {ARGS.size}, log2(pixels) = {log_pixels:.1f}; best of {ARGS.repeats}"
    )

    print("\nNon-separable disc kernels: direct vs FFT")
    discs = [(f"{k}x{k}", disc(k)) for k in (3, 5, 7, 9, 11, 15, 21, 31)]
    direct = compare(image, discs, "direct", lambda k: int((k != 0).sum()), "kernel")

    print("\nSeparable Gaussian kernels: separable vs FFT")
    gaussians = [(f"sigma {s}", gaussian_kernel(s)) for s in (1, 2, 4, 8, 16, 32)]
    separable = compare(image, gaussians, "separable", lambda k: sum(k.shape), "kernel")

    for name, value in (("non-separable", direct), ("separable", separable)):
        if value is None:
            print(f"\n{name}: the FFT never won in this range")
        else:
            ratio = value / log_pixels
            print(f"\n{name}: FFT faster from about {value} passes = {ratio:.1f} x log2(pixels)")


PARSER = argparse.ArgumentParser(description=__doc__.splitlines()[0])
PARSER.add_argument("--size", type=int, default=1024, help="Image side in pixels (default: 1024).")
PARSER.add_argument(
    "--repeats", type=int, default=3, help="Timings per case; the fastest counts (default: 3)."
)

if __name__ == "__main__":
    ARGS = PARSER.parse_args()
    main()
