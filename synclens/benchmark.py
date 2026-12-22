import numpy as np

from .core import estimate_offset


def synthetic_signals(seed, offset_ms, fps=25, seconds=16, noise=.16, dropout=.08):
    """Generate independent noisy observations of irregular speech activity."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * fps) / fps
    events = np.zeros(len(t))
    for center in rng.uniform(.2, seconds - .2, 45):
        events += rng.uniform(.3, 1) * np.exp(-.5 * ((t - center) / rng.uniform(.045, .13)) ** 2)
    mouth = events + rng.normal(0, noise * np.std(events), size=t.size)
    delayed = np.interp(t - offset_ms / 1000, t, events, left=np.nan, right=np.nan)
    audio = delayed + rng.normal(0, noise * np.std(events), size=t.size)
    mouth[rng.random(t.size) < dropout] = np.nan
    return t, mouth, audio


def run_benchmark():
    cases = []
    for seed in range(20):
        for offset in (-240, -120, 0, 120, 240):
            for noise in (.12, .35):
                _, mouth, audio = synthetic_signals(seed, offset, noise=noise)
                result = estimate_offset(mouth, audio, 25)
                error = None if result.offset_ms is None else abs(result.offset_ms - offset)
                cases.append({"seed": seed, "truth_ms": offset, "noise": noise, "error_ms": error, **result.to_dict()})
    estimated = [case for case in cases if case["error_ms"] is not None]
    return {"cases": cases, "summary": {"trials": len(cases), "estimated": len(estimated),
            "within_one_frame": sum(case["error_ms"] <= 40 for case in estimated),
            "median_absolute_error_ms": float(np.median([case["error_ms"] for case in estimated])) if estimated else None}}
