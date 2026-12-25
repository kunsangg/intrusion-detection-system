"""Command line entry point: see `ids --help`."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from . import adapt, data, hybrid, models, predict, train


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

    local = commands.add_parser(
        "adapt", help="fit the hybrid detector to your network, to cut false alarms"
    )
    local.add_argument("sample", type=Path,
                       help=f"normal traffic from that network, at least {hybrid.MIN_LOCAL} "
                            f"records and ideally {adapt.SAMPLE_SIZE:,}, with no attacks in it")
    local.add_argument("--false-alarm-budget", type=float, default=hybrid.DEFAULT_BUDGET)
    local.add_argument("--data-dir", type=Path, default=Path("data"))
    local.add_argument("--models-dir", type=Path, default=Path("models"))

    compare = commands.add_parser(
        "evaluate-adapt", help="measure what adapting is worth, and write demo files to data/"
    )
    compare.add_argument("--data-dir", type=Path, default=Path("data"))
    compare.add_argument("--models-dir", type=Path, default=Path("models"))
    compare.add_argument("--reports-dir", type=Path, default=Path("reports"))

    classify = commands.add_parser("predict", help="classify traffic in an NSL-KDD format file")
    classify.add_argument("input", type=Path)
    classify.add_argument("--model", type=Path, default=Path("models/hybrid.joblib"))
    classify.add_argument("--output", type=Path, help="write every prediction to this CSV")

    board = commands.add_parser("dashboard", help="explore alerts and results in a browser")
    board.add_argument("--port", type=int, default=8501)
    board.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    board.add_argument("--data-dir", type=Path, default=Path("data"))
    board.add_argument("--models-dir", type=Path, default=Path("models"))
    board.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser


def run_dashboard(args: argparse.Namespace) -> int:
    if importlib.util.find_spec("streamlit") is None:
        print('error: the dashboard needs Streamlit. Run: pip install -e ".[dashboard]"',
              file=sys.stderr)
        return 1
    folders = {
        "IDS_DATA_DIR": args.data_dir, "IDS_MODELS_DIR": args.models_dir,
        "IDS_REPORTS_DIR": args.reports_dir,
    }
    command = [
        sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("dashboard.py")),
        # Only this computer can open it: there is no login.
        "--server.address", "localhost", "--server.port", str(args.port),
        "--server.headless", str(args.no_browser).lower(),
        "--server.maxUploadSize", "100", "--client.toolbarMode", "minimal",
        "--browser.gatherUsageStats", "false",
        "--theme.light.primaryColor", "#257de0", "--theme.dark.primaryColor", "#338ced",
    ]
    env = os.environ | {name: str(folder.resolve()) for name, folder in folders.items()}
    try:
        return subprocess.run(command, env=env).returncode
    except KeyboardInterrupt:
        return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "dashboard":
        return run_dashboard(args)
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
        elif args.command == "adapt":
            path = adapt.adapt(
                args.data_dir, args.models_dir, args.sample, args.false_alarm_budget
            )
            print(f"Model: {path}\nUse it with: ids predict FILE --model {path}")
        elif args.command == "evaluate-adapt":
            adapt.run_evaluation(args.data_dir, args.models_dir, args.reports_dir)
            print((args.reports_dir / "adapted.md").read_text(encoding="utf-8"))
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
            "adapt": " Check the path, or run `ids download` first.",
            "evaluate-adapt": " Run `ids download`, then `ids train-hybrid` first.",
            "predict": " Check the path, or run `ids train-hybrid` first.",
        }
        print(f"error: file not found: {error.filename}.{hint.get(args.command, '')}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
