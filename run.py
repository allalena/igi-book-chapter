"""Command-line entry point.

    python run.py <dataset> [stage ...]

dataset: ieee_cis | baf | synthetic
stages:  prepare library frontier constrained exact scaling stability sequencing figures
         (default: all, in that order)

Raw data is read from data/<dataset>/, intermediate files go to
work/<dataset>/ and results to results/<dataset>/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from rso import experiments as E

ROOT = Path(__file__).resolve().parent
STAGES = ("prepare", "library", *E.EXPERIMENTS, "figures")


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in E.CONFIGS:
        print(__doc__)
        return 2
    cfg = E.CONFIGS[argv[0]]
    stages = argv[1:] or STAGES
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        print(f"unknown stage(s): {unknown}\n{__doc__}")
        return 2
    paths = E.Paths(ROOT, cfg.dataset)
    bundle = None
    for stage in stages:
        t0 = time.perf_counter()
        print(f"\n=== {cfg.dataset}: {stage} ===", flush=True)
        if stage == "prepare":
            E.prepare(cfg, paths)
        elif stage == "library":
            E.build_library(cfg, paths)
            bundle = None
        elif stage == "figures":
            from rso import figures
            figures.make_all(paths)
        else:
            bundle = bundle or E.load_bundle(paths)
            E.EXPERIMENTS[stage](cfg, paths, bundle)
        print(f"--- {stage} done in {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
