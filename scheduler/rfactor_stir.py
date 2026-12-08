"""Inspect and run a two-stage row sum (TVM 0.27, LLVM CPU)."""
import numpy as np
import tvm
from tvm import te


def factor_row_sum(rows, width):
    x = te.placeholder((rows, width), name="X", dtype="float32")
    # Every partial sum, including an empty lane at the tail, needs an identity.
    padded = (width + 3) // 4 * 4
    k = te.reduce_axis((0, padded), name="k")
    result = te.compute(
        (rows,),
        lambda i: te.sum(tvm.tirx.if_then_else(k < width, x[i, k], 0.0), axis=k),
        name="sum",
    )
    sch = tvm.s_tir.Schedule(te.create_prim_func([x, result]))
    _, reduction = sch.get_loops(sch.get_sblock("sum"))
    _, lane = sch.split(reduction, factors=[None, 4])
    sch.rfactor(lane, factor_axis=1)
    return sch.mod


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    for width in (1, 8, 13):
        mod = factor_row_sum(5, width)
        if width == 13:
            print(mod.script())
        x = rng.normal(size=(5, width)).astype("float32")
        y = tvm.runtime.empty((5,), "float32", tvm.cpu())
        tvm.compile(mod, target="llvm")["main"](tvm.runtime.tensor(x), y)
        np.testing.assert_allclose(y.numpy(), x.sum(axis=1, dtype="float64"), atol=1e-5, rtol=1e-5)
