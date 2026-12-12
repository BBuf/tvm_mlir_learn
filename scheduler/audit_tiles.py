"""Count the reduction points that survive a generated TVM tile predicate."""
from itertools import product

import tvm

from tile_stir import check


def audit(mod, shape):
    # This exercise assumes the static, zero-based, perfect loop nest from
    # tile_stir.py and one reduction block with bindings (row, column, k).
    stmt = mod["main"].body.block.body
    loops = []
    while isinstance(stmt, tvm.tirx.For):
        assert int(stmt.min) == 0
        loops.append((stmt.loop_var, int(stmt.extent)))
        stmt = stmt.body
    assert isinstance(stmt, tvm.s_tir.SBlockRealize) and stmt.block.name_hint == "C"
    m, k, n = shape
    expected = set(product(range(m), range(n), range(k)))
    accepted = rejected = 0
    for indices in product(*(range(extent) for _, extent in loops)):
        analyzer = tvm.sym.Analyzer()
        for (var, _), value in zip(loops, indices):
            analyzer.bind(var, tvm.tirx.const(value, "int32"))
        if not int(analyzer.simplify(stmt.predicate)):
            rejected += 1
            continue
        point = tuple(int(analyzer.simplify(expr)) for expr in stmt.iter_values)
        if point not in expected:
            raise AssertionError(f"Duplicate or out-of-range point {point} at {indices}")
        expected.remove(point)
        accepted += 1
    if expected:
        raise AssertionError(f"Missing {len(expected)} points, including {min(expected)}")
    print(f"{shape}: {accepted + rejected} candidates, {accepted} accepted, {rejected} rejected")


if __name__ == "__main__":
    for shape in [(8, 5, 8), (5, 7, 3), (8, 7, 3), (5, 7, 4), (1, 1, 1)]:
        audit(check(*shape), shape)
