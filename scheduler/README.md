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

The MLC chapter explains the tensor-program abstraction and schedule sequence
in English and Chinese. Its teaching notebooks use their own pinned tooling.
[MLC chapter](https://book.mlc.ai/chapter_tensor_program/index.html) · [中文版](https://book-zh.mlc.ai/chapter_tensor_program/index.html)
