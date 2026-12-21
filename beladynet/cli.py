"""Command-line interface: ``beladynet <command>``.

trace      generate the workload traces (C++ tracegen) and trace statistics
simulate   run one simulation, or (no --workload) the baseline policy sweep
dataset    Belady-labelled feature datasets for every workload
train      train all predictors (logistic regression, MLP, LSTM, perceptron)
eval       export, quantize, simulate and score all variants; hardware cost; ablation
explore    design-space exploration (surrogate + agent)
figures    regenerate docs/figures
readme     render README.md from docs/README.template.md and results/
all        every step above, in order
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from . import config, paths


def cmd_trace(args: argparse.Namespace) -> None:
    from . import traces

    paths.ensure_dirs()
    cmd = [str(paths.executable("beladynet_tracegen")), "--out", str(paths.TRACES)]
    cmd += ["--workload", args.workload] + (["--small"] if args.small else [])
    subprocess.run(cmd, check=True)
    traces.main()


def cmd_simulate(args: argparse.Namespace) -> None:
    from . import sim

    if args.workload in (None, "all"):
        sim.run_baselines()
        return
    h = config.load().hierarchy
    job = sim.Job.default(
        args.workload,
        args.policy,
        levels=args.levels or h.levels,
        inclusive=args.inclusive or h.inclusive,
        model=args.model,
    )
    print(json.dumps(sim.run_one(job), indent=2))


def cmd_dataset(_: argparse.Namespace) -> None:
    from . import dataset

    dataset.dump_all()


def cmd_train(_: argparse.Namespace) -> None:
    from . import train

    train.run()


def cmd_eval(args: argparse.Namespace) -> None:
    from . import ablation, evaluate, hwcost

    evaluate.run()
    hwcost.build_table()
    if not args.no_ablation:
        ablation.run()


def cmd_explore(args: argparse.Namespace) -> None:
    from . import dse

    dse.run(exhaustive=not args.no_ground_truth)


def cmd_figures(_: argparse.Namespace) -> None:
    from . import figures

    figures.main()


def cmd_readme(_: argparse.Namespace) -> None:
    from . import report

    report.main()


STEPS = [
    ("trace", cmd_trace),
    ("simulate", cmd_simulate),
    ("dataset", cmd_dataset),
    ("train", cmd_train),
    ("eval", cmd_eval),
    ("explore", cmd_explore),
    ("figures", cmd_figures),
    ("readme", cmd_readme),
]


def cmd_all(args: argparse.Namespace) -> None:
    """Runs every step; step timings are saved before the README is rendered so the README
    can quote how long the pipeline took on this machine."""
    timings: dict[str, float] = {}
    t_all = time.perf_counter()
    for name, fn in STEPS:
        if name == "readme":
            paths.RESULTS.mkdir(parents=True, exist_ok=True)
            (paths.RESULTS / "pipeline_timings.json").write_text(
                json.dumps(
                    {
                        "steps_seconds": timings,
                        "total_seconds": round(time.perf_counter() - t_all, 1),
                        "cpu_count": os.cpu_count(),
                    },
                    indent=2,
                )
            )
        print(f"\n=== beladynet {name} ===", flush=True)
        t0 = time.perf_counter()
        fn(args)
        timings[name] = round(time.perf_counter() - t0, 1)
    print("\nstep timings (s):", json.dumps(timings))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="beladynet", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("trace", help="generate workload traces")
    t.add_argument("--workload", default="all")
    t.add_argument("--small", action="store_true", help="tiny inputs (tests)")

    s = sub.add_parser("simulate", help="one simulation, or the baseline sweep")
    s.add_argument("--workload", help="omit to run the baseline sweep on all workloads")
    s.add_argument("--policy", default="lru", help="lru|random|srrip|hawkeye|learned|belady")
    s.add_argument("--levels", help='e.g. "L1:16K:4:4,L2:64K:8:12,L3:256K:16:40"')
    s.add_argument("--inclusive", action="store_true")
    s.add_argument("--model", help="exported model file for --policy learned")

    sub.add_parser("dataset", help="Belady-labelled datasets")
    sub.add_parser("train", help="train all predictors")
    e = sub.add_parser("eval", help="evaluate variants in the simulator")
    e.add_argument("--no-ablation", action="store_true", help="skip the training-set ablation")
    x = sub.add_parser("explore", help="design-space exploration")
    x.add_argument(
        "--no-ground-truth",
        action="store_true",
        help="skip simulating the whole space (no scoring of the search)",
    )
    sub.add_parser("figures", help="regenerate figures")
    sub.add_parser("readme", help="render README.md from results")
    a = sub.add_parser("all", help="the full pipeline")
    a.set_defaults(
        workload="all",
        small=False,
        no_ablation=False,
        no_ground_truth=False,
        policy="lru",
        levels=None,
        inclusive=False,
        model=None,
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    (dict(STEPS) | {"all": cmd_all})[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
