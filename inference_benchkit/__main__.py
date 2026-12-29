"""Command-line interface for checking a pair of local inference profiles."""

import argparse
import http.client
import json
import subprocess
from functools import partial
from pathlib import Path

from .benchmark import compare, complete, measure
from .profiles import PROFILES, launch_args


def demo():
    cases = [
        {"id": "sum", "prompt": "1 + 1", "expected": "2"},
        {"id": "subtraction", "prompt": "4 - 2", "expected": "2"},
    ]

    def run(rate):
        def mock_response(payload):
            return {
                "tokens": [21], "content": "2", "stop_type": "eos",
                "timings": {"predicted_per_second": rate},
            }

        return measure(cases, mock_response, synthetic=True)

    return compare(run(50), run(55))


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="inference-benchkit")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="compare invented samples offline")
    for action in ("plan", "serve"):
        launch = commands.add_parser(action, help=f"{action} a local llama-server profile")
        launch.add_argument("profile", choices=PROFILES)
        launch.add_argument("--model", type=Path, required=True)
        launch.add_argument("--binary", default="llama-server")
        launch.add_argument("--draft", type=Path)
        launch.add_argument("--context", type=int, default=98304)
        launch.add_argument("--gpu-layers", type=int, default=99)
        launch.add_argument("--port", type=int, default=8080)

    bench = commands.add_parser("measure", help="sample an existing local server")
    bench.add_argument("--port", type=int, default=8080)
    bench.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases.json"))
    bench.add_argument("--repeat", type=int, default=2)
    bench.add_argument("--predict", type=int, default=64)
    bench.add_argument("--out", type=Path, required=True)

    pair = commands.add_parser("compare", help="compare two saved runs")
    pair.add_argument("baseline", type=Path)
    pair.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action in ("plan", "serve"):
            result = launch_args(args.profile, args.model, binary=args.binary,
                                 context=args.context, draft=args.draft,
                                 gpu_layers=args.gpu_layers, port=args.port)
            if args.action == "serve":
                for path in (args.model, args.draft):
                    if path is not None and not path.is_file():
                        parser.error(f"missing file: {path}")
                return subprocess.run(result).returncode
        elif args.action == "measure":
            if args.out.exists():
                parser.error("choose a new output file")
            result = measure(load(args.cases), partial(complete, args.port),
                             repeat=args.repeat, predict=args.predict)
            with args.out.open("x", encoding="utf-8") as output:
                json.dump(result, output, indent=2, allow_nan=False)
                output.write("\n")
            return 0
        elif args.action == "compare":
            result = compare(load(args.baseline), load(args.candidate))
        else:
            result = demo()
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.action == "compare" and not result["parity"]:
            return 1
        return 0
    except (ValueError, OSError, http.client.HTTPException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
