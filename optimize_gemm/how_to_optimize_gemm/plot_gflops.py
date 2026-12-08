"""Plot the size/GFLOP/s/error rows printed by test_matrix_multiply.cpp."""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt


def read_results(path):
    sizes, rates = [], []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            size, rate, error = fields
            size, rate, error = int(size), float(rate), float(error)
            if size <= 0 or rate < 0 or error < 0 or not all(map(math.isfinite, (rate, error))):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: expected size, GFLOP/s and maximum error") from exc
        sizes.append(size)
        rates.append(rate)
    if not sizes:
        raise ValueError(f"{path}: empty benchmark output")
    return sizes, rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("now.txt"))
    parser.add_argument("--label", default="MY_MMult_4x4_8")
    parser.add_argument("--output", type=Path, default=Path("MY_MMult_4x4_8.png"))
    args = parser.parse_args()
    sizes, rates = read_results(args.input)
    fig, ax = plt.subplots()
    ax.plot(sizes, rates, label=args.label)
    ax.set(xlabel="Matrix dimension", ylabel="GFLOP/s")
    ax.legend()
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
