# Scheduling exercises

The historical `tile.py` maps the two spatial axes of a TE stage to four
loops. On the TVM 0.27.0.post1 wheel, run `python scheduler/tile_stir.py`
from the repository root for the block-schedule version.

Read the printed loop order from outside in. With 4×4 tiles a 5×3 result
needs two outer row iterations and one outer column iteration. The last row
tile has only one valid row; the column tile always has only three valid
columns. Inspect the block predicate before moving or vectorizing the inner
loops. The reduction still spans all seven elements for each valid result.
The example runs both schedules on LLVM and checks every output value.

For `M=5, K=7, N=3`, the generated block contains the predicate below.
Try changing the row count to eight and inspect which bound the scheduler removes.

```python
T.where(i_0 * 4 + i_1 < 5 and j_0 * 4 + j_1 < 3)
```

## Which iterations actually update C?

Run `python scheduler/audit_tiles.py` with the same TVM wheel. Each row runs both LLVM modules against NumPy. The script also walks the scheduled IR, binds each loop index to a concrete value, and simplifies the actual block predicate. It removes every accepted `(row, column, reduction index)` from an independent set of expected coordinates. A duplicate, a missing reduction term or an out-of-bounds coordinate fails the check even if the final **count** looks right.

| M × K × N | Candidate iterations | Accepted | Rejected |
| --- | ---: | ---: | ---: |
| 8 × 5 × 8 | 320 | 320 | 0 |
| 5 × 7 × 3 | 224 | 105 | 119 |
| 8 × 7 × 3 | 224 | 168 | 56 |
| 5 × 7 × 4 | 224 | 140 | 84 |
| 1 × 1 × 1 | 16 | 1 | 15 |

For `(5, 7, 3)` two tiles visit 8 × 4 potential outputs. Only 5 × 3 are valid. Seven reduction steps for each of the 17 padded positions account for all 119 rejected points. Filling in just the row tail changes that count to 56. Filling in just the column tail changes it to 84.

The audit enumerates this example’s small static int32 loop nest before lowering. A rejected coordinate describes a predicate in the scheduled IR. LLVM may simplify that predicate or change the loop bounds, so the counts cannot predict the number of dynamic branches or elapsed time.

The MLC chapter explains the tensor-program abstraction and schedule sequence
in English and Chinese. Its teaching notebooks use their own pinned tooling.
[MLC chapter](https://book.mlc.ai/chapter_tensor_program/index.html) · [中文版](https://book-zh.mlc.ai/chapter_tensor_program/index.html)
