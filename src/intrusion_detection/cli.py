"""Command line entry point: ids download | train | train-hybrid | predict."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import data, hybrid, models, predict, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ids", description="Intrusion Detection System Using Machine Learning Algorithms"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="fetch the NSL-KDD dataset (22.5 MB)")
    download.add_argument("--data-dir", type=Path, default=Path("data"))

    fit = commands.add_parser("train", help="train and compare the algorithms")
    fit.add_argument("--task", choices=data.TASKS, default="binary")
    fit.add_argument("--algorithms", nargs="+", choices=list(models.ALGORITHMS), metavar="NAME",
                     help=f"subset to train, from: {', '.join(models.ALGORITHMS)}")
    fit.add_argument("--data-dir", type=Path, default=Path("data"))
    fit.add_argument("--models-dir", type=Path, default=Path("models"))
    fit.add_argument("--reports-dir", type=Path, default=Path("reports"))

    combined = commands.add_parser(
        "train-hybrid", help="train the hybrid detector, which is better at new attacks"
    )
    combined.add_argument("--false-alarm-budget", type=float, default=hybrid.DEFAULT_BUDGET,
                          help="share of normal traffic it may flag (default: %(default)s)")
    combined.add_argument("--data-dir", type=Path, default=Path("data"))
    combined.add_argument("--models-dir", type=Path, default=Path("models"))
    combined.add_argument("--reports-dir", type=Path, default=Path("reports"))

    classify = commands.add_parser("predict", help="classify traffic in an NSL-KDD format file")
    classify.add_argument("input", type=Path)
    classify.add_argument("--model", type=Path, default=Path("models/hybrid.joblib"))
    classify.add_argument("--output", type=Path, help="write every prediction to this CSV")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "download":
            data.download(args.data_dir)
        elif args.command == "train":
            report = train.run(
                args.data_dir, args.models_dir, args.reports_dir, args.task, args.algorithms
            )
            print(f"\nSelected: {report['selected']}")
            print(f"Model:    {args.models_dir / (args.task + '.joblib')}")
            print(f"Report:   {args.reports_dir / (args.task + '.md')}")
        elif args.command == "train-hybrid":
            hybrid.run(args.data_dir, args.models_dir, args.reports_dir, args.false_alarm_budget)
            print((args.reports_dir / "hybrid.md").read_text(encoding="utf-8"))
            print(f"Model: {args.models_dir / 'hybrid.joblib'}")
        else:
            result = predict.predict(args.model, args.input)
            print(result["prediction"].value_counts().to_string())
            if args.output:
                result.to_csv(args.output, index=False)
                print(f"\nSaved to {args.output}")
    except FileNotFoundError as error:
        hint = {
            "train": " Run `ids download` first.",
            "train-hybrid": " Run `ids download` first.",
            "predict": " Check the path, or run `ids train-hybrid` first.",
        }
        print(f"error: file not found: {error.filename}.{hint.get(args.command, '')}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
