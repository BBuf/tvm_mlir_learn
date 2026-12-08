#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

python3 optimize_gemm/auto_scheduler/inspect_log.py > "$work/trials.json"
python3 - "$work/trials.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    groups = json.load(file)
assert sorted(group["good"] for group in groups) == [10, 10, 50]
assert all(group["failed"] == 0 and group["best"]["seconds"] > 0 for group in groups)
PY

python3 paper_reading/roller_tile.py --m 16 --n 32 --k-tile 8 --k-total 16 --read-c > "$work/traffic"
grep -Fx 'Ideal total traffic bytes 5632' "$work/traffic"
grep -Fx 'FLOPs 16384' "$work/traffic"

"${CXX:-c++}" -std=c++11 -O1 "-fsanitize=${SANITIZERS:-undefined}" -fno-sanitize-recover=all \
    optimize_gemm/how_to_optimize_gemm/test_fringe.cpp -o "$work/test-fringe"
"$work/test-fringe"
