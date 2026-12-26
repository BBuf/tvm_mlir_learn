# Tiling a matmul with TVM

[The original TE example](tile.py) tiles a 1024 × 1024 result by 32. Every tile fits, so the loop bounds hide what happens at the edge. [The block schedule](tile_stir.py) uses two `split` calls and a `reorder` with 4 × 4 tiles. Its 5 × 3 result has a tail in both directions.

Run these from the repository root with the [TVM 0.27.0.post1 CPU wheel](../compile_tvm_in_docker.md#try-the-wheel-first).

```sh
python scheduler/tile_stir.py
python scheduler/audit_tiles.py
```

For M = 5, K = 7, N = 3 the first script prints this guard.

```python
T.where(i_0 * 4 + i_1 < 5 and j_0 * 4 + j_1 < 3)
```

The second row tile starts at row 4. Only `i_1 = 0` survives there. Both tiles skip column 3. Each valid output still needs all seven products.

## Which iterations actually update C?

[The audit](audit_tiles.py) checks both LLVM builds against NumPy. It also walks the scheduled IR and evaluates the guard for every loop iteration. It crosses each accepted `(row, column, k)` off the set of expected points. That catches a duplicated term paired with a missing one even when the count stays the same.

| M × K × N | Candidate iterations | Accepted | Rejected |
| --- | ---: | ---: | ---: |
| 8 × 5 × 8 | 320 | 320 | 0 |
| 5 × 7 × 3 | 224 | 105 | 119 |
| 8 × 7 × 3 | 224 | 168 | 56 |
| 5 × 7 × 4 | 224 | 140 | 84 |
| 1 × 1 × 1 | 16 | 1 | 15 |

There are 32 output positions across the two tiles and only 15 valid ones. That leaves `(32 − 15) × 7 = 119` rejected updates. These counts come from the scheduled IR. LLVM can change the bounds or simplify the predicate before the CPU sees it.

## Does C keep its old value?

The [MLIR example](../paper_reading/lowering_matmul.mlir) computes `C += A @ B`. Here the TE reduction computes `C = A @ B`. A zero output buffer makes the two look identical. Fill it with 7 and the difference is visible even with all-ones inputs.

```sh
python - <<'PY'
import numpy as np
import tvm
from scheduler.tile_stir import make_schedule

original, tiled = make_schedule(2, 3, 4)
a = tvm.runtime.tensor(np.ones((2, 3), dtype="float32"))
b = tvm.runtime.tensor(np.ones((3, 4), dtype="float32"))
for mod in (original, tiled):
    c = tvm.runtime.tensor(np.full((2, 4), 7, dtype="float32"))
    tvm.compile(mod, target="llvm")["main"](a, b, c)
    np.testing.assert_array_equal(c.numpy(), np.full((2, 4), 3))
    print(c.numpy()[0, 0])
PY
```

Both versions print `3.0`. In `tiled.script()`, look for `T.init()` inside the C block. It resets each output once before the reduction. The MLIR function would leave 10 at the same position.

[Factoring a row sum](../readings/compiler-engineering.md#2-reduction-and-layout) moves the initialization into two blocks. The [MLC chapter](https://book.mlc.ai/chapter_tensor_program/index.html) and [中文版](https://book-zh.mlc.ai/chapter_tensor_program/index.html) explain scheduling with their own notebook environment.
