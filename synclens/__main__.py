import argparse
import json
from pathlib import Path

from .benchmark import run_benchmark
from .core import analyze_segments


def main():
    parser = argparse.ArgumentParser(description="Local audiovisual timing diagnostics")
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--output", type=Path, default=Path("demo/benchmark.json"))
    analyze = commands.add_parser("analyze")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--model", type=Path, required=True)
    analyze.add_argument("--ffmpeg", help="Override the bundled FFmpeg executable")
    analyze.add_argument("--window", type=float, default=8)
    analyze.add_argument("--max-lag-ms", type=float, default=400)
    analyze.add_argument("--output", type=Path, default=Path("report.json"))
    args = parser.parse_args()
    if args.command == "benchmark":
        result = run_benchmark()
        print(json.dumps(result["summary"], indent=2))
    else:
        from .video import extract_signals
        mouth, audio, fps = extract_signals(args.video, args.model, args.ffmpeg)
        result = analyze_segments(mouth, audio, fps, args.window, args.max_lag_ms)
        print(json.dumps(result["overall"], indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
