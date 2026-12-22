"""Evaluate timing recovery after muxing controlled offsets into real speech video."""
import argparse
import json
import subprocess
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from synclens.core import analyze_segments
from synclens.video import extract_signals


OFFSETS_MS = (-240, -120, 0, 120, 240)


def ffmpeg(*args):
    subprocess.run([get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def make_base(source, output, start_seconds, duration):
    ffmpeg("-ss", start_seconds, "-i", source, "-t", duration,
           "-vf", "fps=25,scale=640:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-ac", 1, "-ar", 16000, output)


def make_shifted(base, output, offset_ms, duration):
    if offset_ms >= 0:
        audio_filter = f"adelay={offset_ms}:all=1,atrim=duration={duration}"
    else:
        amount = -offset_ms / 1000
        audio_filter = f"atrim=start={amount},asetpts=PTS-STARTPTS,apad=pad_dur={amount},atrim=duration={duration}"
    ffmpeg("-i", base, "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy",
           "-af", audio_filter, "-c:a", "aac", "-t", duration, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", nargs=3, metavar=("NAME", "VIDEO", "START"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--duration", type=int, default=16)
    parser.add_argument("--workdir", type=Path, default=Path("demo/video-tests"))
    parser.add_argument("--output", type=Path, default=Path("demo/real_video_results.json"))
    args = parser.parse_args()
    if args.duration < 8:
        parser.error("Use at least eight seconds of footage per clip")
    args.workdir.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, source, start in args.source:
        base = args.workdir / f"{name}_base.mp4"
        make_base(Path(source), base, float(start), args.duration)
        clip_results = []
        for offset in OFFSETS_MS:
            video = args.workdir / f"{name}_{offset:+d}ms.mp4"
            make_shifted(base, video, offset, args.duration)
            mouth, audio, fps = extract_signals(video, args.model)
            report = analyze_segments(mouth, audio, fps, window_seconds=8)
            row = {"clip": name, "source_start_s": float(start), "duration_s": args.duration,
                   "injected_ms": offset, **report}
            clip_results.append(row)
            print(f"{name} {offset:+d} ms: {report['overall']}", flush=True)
        baseline = next(case["overall"]["offset_ms"] for case in clip_results if case["injected_ms"] == 0)
        for case in clip_results:
            estimated = case["overall"]["offset_ms"]
            case["baseline_ms"] = baseline
            case["relative_error_ms"] = (round(abs(estimated - baseline - case["injected_ms"]), 2)
                                         if estimated is not None and baseline is not None else None)
        cases.extend(clip_results)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"cases": cases}, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
