"""Observe a Relax pass and compare executable semantics before and after it."""
from collections import Counter

import numpy as np
import tvm
from tvm import relax


def build_module():
    x = relax.Var("x", relax.TensorType([3], "float32"))
    builder = relax.BlockBuilder()
    with builder.function("main", [x]):
        with builder.dataflow():
            a = relax.const(np.array([2, -1, 0], dtype="float32"))
            b = relax.const(np.array([3, 2, -4], dtype="float32"))
            factor = builder.emit(relax.op.add(a, b))
            result = builder.emit_output(relax.op.multiply(x, factor))
        builder.emit_func_output(result)
    return builder.get()


def op_counts(module):
    counts = Counter()

    def visit(expr):
        if isinstance(expr, relax.Call) and isinstance(expr.op, tvm.ir.Op):
            counts[expr.op.name] += 1

    relax.analysis.post_order_visit(module["main"].body, visit)
    return counts


if __name__ == "__main__":
    before = build_module()
    after = relax.transform.FoldConstant()(before)
    assert op_counts(before) == {"relax.add": 1, "relax.multiply": 1}
    assert op_counts(after) == {"relax.multiply": 1}
    for label, module in (("before", before), ("after", after)):
        print(label, op_counts(module))
        print(module.script())
        vm = relax.VirtualMachine(tvm.compile(module, target="llvm"), tvm.cpu())
        for x in (np.zeros(3, dtype="float32"), np.array([2, -3, 7], dtype="float32")):
            actual = vm["main"](tvm.runtime.tensor(x)).numpy()
            np.testing.assert_array_equal(actual, x * [5, 1, -4])
