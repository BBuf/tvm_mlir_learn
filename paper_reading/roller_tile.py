"""Idealized traffic for one aligned GEMM output tile over a full K reduction."""
import argparse


def estimate(m, n, k_tile, k_total, stages, input_bytes, output_bytes, read_c=False):
    if min(m, n, k_tile, k_total, stages, input_bytes, output_bytes) <= 0:
        raise ValueError("dimensions, stages and element widths must be positive")
    if k_total % k_tile:
        raise ValueError("this example requires a whole number of K tiles")
    panel_bytes = (m + n) * k_tile * input_bytes
    input_traffic = (k_total // k_tile) * panel_bytes
    output_traffic = m * n * output_bytes * (2 if read_c else 1)
    traffic = input_traffic + output_traffic
    flops = 2 * m * n * k_total
    return stages * panel_bytes, traffic, flops, flops / traffic


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("m", 64), ("n", 64), ("k-tile", 32), ("k-total", 128),
                          ("stages", 2), ("input-bytes", 2), ("output-bytes", 4)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--read-c", action="store_true", help="Model C += A @ B")
    args = parser.parse_args()
    try:
        storage, traffic, flops, intensity = estimate(**vars(args))
    except ValueError as error:
        parser.error(str(error))
    print(f"Staged A/B bytes {storage}\nIdeal total traffic bytes {traffic}"
          f"\nFLOPs {flops}\nArithmetic intensity {intensity:.3f} FLOP/byte")
