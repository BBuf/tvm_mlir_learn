"""Tile the spatial loops of a TE matmul using TVM 0.27 block schedules."""
import numpy as np
import tvm
from tvm import te


def make_schedule(m, k, n):
    a = te.placeholder((m, k), name="A")
    b = te.placeholder((k, n), name="B")
    rk = te.reduce_axis((0, k), name="rk")
    c = te.compute((m, n), lambda i, j: te.sum(a[i, rk] * b[rk, j], axis=rk), name="C")
    func = te.create_prim_func([a, b, c])
    sch = tvm.s_tir.Schedule(func)
    i, j, reduction = sch.get_loops(sch.get_sblock("C"))
    io, ii = sch.split(i, factors=[None, 4])
    jo, ji = sch.split(j, factors=[None, 4])
    sch.reorder(io, jo, ii, ji, reduction)
    return func, sch.mod


def check(m, k, n):
    func, scheduled = make_schedule(m, k, n)
    rng = np.random.default_rng(0)
    a = rng.normal(size=(m, k)).astype("float32")
    b = rng.normal(size=(k, n)).astype("float32")
    for mod in (func, scheduled):
        out = tvm.runtime.empty((m, n), "float32", tvm.cpu())
        tvm.compile(mod, target="llvm")["main"](tvm.runtime.tensor(a), tvm.runtime.tensor(b), out)
        np.testing.assert_allclose(out.numpy(), a @ b, rtol=1e-5, atol=1e-5)
    return scheduled


if __name__ == "__main__":
    for shape in [(8, 5, 8), (5, 7, 3), (1, 1, 1)]:
        mod = check(*shape)
        if shape == (5, 7, 3):
            print(mod.script())
