"""Regenerate the synthetic timing diagnostic visualization."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from synclens.benchmark import synthetic_signals
from synclens.core import estimate_offset


def main():
    t, mouth, audio = synthetic_signals(19, 240)
    result = estimate_offset(mouth, audio, 25)
    shift = round(result.offset_ms * 25 / 1000)
    corrected = np.r_[audio[shift:], np.full(shift, np.nan)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True, layout="constrained")
    for axis, signal, title in zip(axes, (audio, corrected), ("Before: injected delay +240 ms", "After: estimated +240 ms removed")):
        axis.plot(t, mouth, label="Mouth aperture proxy", color="#206a9b", linewidth=1.8)
        axis.plot(t, signal, label="Audio energy proxy", color="#d35c35", linewidth=1.5, alpha=.85)
        axis.set(title=title, ylabel="Activity", xlim=(3, 8))
        axis.grid(alpha=.18)
        axis.legend(loc="upper right", frameon=False)
    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle("SyncLens | Controlled timing experiment", fontsize=15, fontweight="bold")
    fig.savefig(Path(__file__).with_name("alignment.png"), dpi=160)


if __name__ == "__main__":
    main()
