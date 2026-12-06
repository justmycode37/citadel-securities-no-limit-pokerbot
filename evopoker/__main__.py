"""Command line interface for evopoker."""

from __future__ import annotations

import argparse
import sys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evopoker")
    sub = parser.add_subparsers(dest="command", required=True)
    evolve = sub.add_parser("evolve", help="start an evolutionary run")
    evolve.add_argument("--config", required=True)
    evolve.add_argument("--out", required=True)
    evolve.add_argument("--generations", type=int)
    evolve.add_argument("--workers", type=int)
    evolve.add_argument("--seed", type=int)
    resume = sub.add_parser("resume", help="continue a checkpointed run")
    resume.add_argument("--run", required=True)
    resume.add_argument("--generations", type=int)
    resume.add_argument("--workers", type=int)
    report = sub.add_parser("report", help="write the self-contained HTML report")
    report.add_argument("--run", required=True)
    report.add_argument("--out")
    sub.add_parser("founders-check", help="validate available founder files")
    # These parser entries forward the remaining arguments to the poker-side CLI.
    sub.add_parser("bench", help="run the held-out benchmark")
    sub.add_parser("play", help="play against a poker policy")
    sub.add_parser("champion", help="benchmark one run or run a staged two-run champion playoff")
    return parser


def main(argv: list[str] | None = None) -> int:
    args, remainder = _parser().parse_known_args(argv)
    if args.command == "evolve":
        from .playground import evolve
        run_dir = evolve(args.config, args.out, args.generations, args.workers, args.seed)
        print(run_dir)
        return 0
    if args.command == "resume":
        from .playground import resume_run
        run_dir = resume_run(args.run, args.generations, args.workers)
        print(run_dir)
        return 0
    if args.command == "report":
        from .report import build_report
        path = build_report(args.run, args.out)
        print(path)
        return 0
    if args.command == "founders-check":
        from .founders import check_founders
        ok, messages = check_founders()
        print("\n".join(messages))
        return 0 if ok else 1
    if args.command in {"bench", "play", "champion"}:
        from . import poker_cli
        forwarded = list(remainder)
        if args.command == "bench":
            return int(poker_cli.bench_main(forwarded) or 0)
        if args.command == "play":
            return int(poker_cli.play_main(forwarded) or 0)
        return int(poker_cli.champion_main(forwarded) or 0)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
