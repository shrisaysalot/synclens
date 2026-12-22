"""Summarize the measured offsets and abstentions from the real-video trials."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    demo_dir = Path(__file__).resolve().parent
    cases = []
    for filename in ("real_video_results.json", "real_video_holdout.json"):
        cases.extend(json.loads((demo_dir / filename).read_text(encoding="utf-8"))["cases"])

    clips = list(dict.fromkeys(case["clip"] for case in cases))
    offsets = sorted({case["injected_ms"] for case in cases})
    raw = np.full((len(clips), len(offsets)), np.nan)
    errors = raw.copy()
    for case in cases:
        row, col = clips.index(case["clip"]), offsets.index(case["injected_ms"])
        if case["overall"]["offset_ms"] is not None:
            raw[row, col] = case["overall"]["offset_ms"]
        if case["relative_error_ms"] is not None:
            errors[row, col] = case["relative_error_ms"]

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.8), layout="constrained")
    for axis, values, title, cmap, vmin, vmax in (
        (axes[0], raw, "Raw estimate (ms) — includes source baseline bias", "RdBu_r", -400, 400),
        (axes[1], errors, "Absolute error after subtracting original clip estimate (ms)", "YlOrRd", 0, 160),
    ):
        colors = plt.get_cmap(cmap).copy()
        colors.set_bad("#e0e4e8")
        axis.imshow(np.ma.masked_invalid(values), cmap=colors, vmin=vmin, vmax=vmax, aspect="auto")
        axis.set(xticks=np.arange(len(offsets)), xticklabels=[f"{o:+d}" for o in offsets],
                 yticks=np.arange(len(clips)), yticklabels=[name.replace("_", " ").title() for name in clips],
                 xlabel="Injected audio shift (ms)", title=title)
        for row in range(len(clips)):
            for col in range(len(offsets)):
                value = values[row, col]
                label = "Abstain" if np.isnan(value) else f"{value:.0f}"
                color = "white" if np.isfinite(value) and (abs(value) > 280 if vmin < 0 else value > 100) else "#17212b"
                axis.text(col, row, label, ha="center", va="center", fontweight="medium", fontsize=10, color=color)
        axis.spines[:].set_visible(False)

    fig.suptitle("SyncLens | Controlled shifts in real speech video", fontsize=15, fontweight="bold")
    fig.savefig(demo_dir / "real_video_results.png", dpi=160)


if __name__ == "__main__":
    main()
