"""Inspect TE → PrimFunc → C and check the same kernel on LLVM (TVM 0.27)."""
import argparse
import numpy as np
import tvm
from tvm import te


def matmul(m, k, n):
    a = te.placeholder((m, k), name="A", dtype="float32")
    b = te.placeholder((k, n), name="B", dtype="float32")
    rk = te.reduce_axis((0, k), name="rk")
    c = te.compute((m, n), lambda i, j: te.sum(a[i, rk] * b[rk, j], axis=rk), name="C")
    return te.create_prim_func([a, b, c]).with_attr("global_symbol", "mmult")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, metavar=("M", "K", "N"), default=(16, 12, 8))
    args = parser.parse_args()
    m, k, n = args.shape
    if min(m, k, n) < 1:
        parser.error("matrix dimensions must be positive")
    func = matmul(m, k, n)
    print(func.script())
    print(tvm.compile(func, target="c").mod.inspect_source())

    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (m, k)).astype("float32")
    b = rng.uniform(-1, 1, (k, n)).astype("float32")
    c = tvm.runtime.empty((m, n), dtype="float32", device=tvm.cpu())
    tvm.compile(func, target="llvm")["mmult"](tvm.runtime.tensor(a), tvm.runtime.tensor(b), c)
    np.testing.assert_allclose(c.numpy(), a @ b, rtol=1e-4, atol=1e-5)
    print(f"Verified ({m}, {k}) @ ({k}, {n})")


if __name__ == "__main__":
    main()
