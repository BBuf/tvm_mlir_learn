"""Summarize v0.6 Ansor JSON-lines measurements without executing their schedules."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(lines):
    groups = {}
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if record["v"] != "v0.6":
                raise ValueError("expected v0.6")
            task = record["i"][0]
            workload, target = task[:2]
            samples, error, _, _ = record["r"]
            key = json.dumps(task, separators=(",", ":"), sort_keys=True)
            state = groups.setdefault(key, dict(workload=workload, target=target,
                                                hardware=task[2:], good=0, failed=0, best=None))
            if error != 0:
                state["failed"] += 1
                continue
            if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
                raise ValueError("invalid successful timing samples")
            cost = median(samples)
            state["good"] += 1
            if state["best"] is None or cost < state["best"]["seconds"]:
                state["best"] = dict(line=number, seconds=cost)
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
    return list(groups.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?", default=Path(__file__).with_name("gemm.json"))
    args = parser.parse_args()
    with args.log.open(encoding="utf-8") as file:
        print(json.dumps(summarize(file), indent=2))
