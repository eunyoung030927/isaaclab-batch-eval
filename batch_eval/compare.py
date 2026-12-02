"""Paired comparison of two evaluations of the same episodes (e.g. the old one-env evaluator vs the batched one).
Stdlib only.

    python -m batch_eval.compare <reference root> <new root>

Each root holds <cell>/eval/metrics.json files (any depth: **/metrics.json); the cell name is the folder two levels
above metrics.json, with a trailing _e<a>-<b> (an episode-range split of one cell) removed, so split runs merge.
Episodes are paired by (cell, episode label, occurrence). Prints per cell, per task (cell name before the first "_")
and overall: success rates, the paired difference with a 95% CI, and how many episodes came out differently.

Reading it: a single 50-episode cell can move by 15-25 %p between two runs of the SAME evaluator (12/02: 24 of 50
episodes flipped between two runs of the original sequential evaluator on one cell). Judge an evaluator change on the
pooled difference and its CI, not on single cells.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def load_root(root: Path) -> dict:
    cells: dict[str, dict] = {}
    for p in sorted(root.glob("**/metrics.json")):
        cell = re.sub(r"_e\d+-\d+$", "", p.parent.parent.name)
        seen = cells.setdefault(cell, {})
        counts: dict = {}
        for e in json.loads(p.read_text())["episodes"]:
            key = json.dumps(e["episode"])
            while (key, counts.get(key, 0)) in seen:
                counts[key] = counts.get(key, 0) + 1
            seen[(key, counts.get(key, 0))] = bool(e["success"])
    return cells


def line(name, t):
    n = t["n"]
    d = (t["b"] - t["a"]) / n
    se = max(((t["ao"] + t["bo"]) / n - d * d) / n, 0) ** 0.5
    return (f"{name:28s} n={n:5d}  ref {t['a'] / n:6.1%}  new {t['b'] / n:6.1%}  diff {d:+6.1%} "
            f"(95% CI {d - 1.96 * se:+.1%}..{d + 1.96 * se:+.1%})  differ {t['ao']}+{t['bo']} = "
            f"{(t['ao'] + t['bo']) / n:.0%}")


def main():
    ref, new = load_root(Path(sys.argv[1])), load_root(Path(sys.argv[2]))
    zero = {"n": 0, "a": 0, "b": 0, "ao": 0, "bo": 0}
    tot, by_task = dict(zero), {}
    for cell in sorted(new):
        if cell not in ref:
            print(f"{cell:28s} (no reference)")
            continue
        keys = sorted(set(ref[cell]) & set(new[cell]))
        a = [ref[cell][k] for k in keys]
        b = [new[cell][k] for k in keys]
        t = {"n": len(keys), "a": sum(a), "b": sum(b), "ao": sum(x and not y for x, y in zip(a, b)),
             "bo": sum(y and not x for x, y in zip(a, b))}
        if t["n"]:
            print(line(cell, t))
        task = by_task.setdefault(cell.split("_")[0], dict(zero))
        for k, v in t.items():
            tot[k] += v
            task[k] += v
    if tot["n"]:
        print()
        for k in sorted(by_task):
            print(line(k, by_task[k]))
        print(line("ALL", tot))


if __name__ == "__main__":
    main()
