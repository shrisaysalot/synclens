from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Alignment:
    offset_ms: float | None
    peak_correlation: float | None
    peak_margin: float | None
    paired_fraction: float
    status: str

    def to_dict(self):
        return asdict(self)


def estimate_offset(mouth, audio, fps, max_lag_ms=400):
    """Positive offset means audio activity occurs later than mouth activity."""
    mouth, audio = np.asarray(mouth, dtype=float), np.asarray(audio, dtype=float)
    if mouth.ndim != 1 or mouth.shape != audio.shape or fps <= 0 or max_lag_ms <= 0:
        raise ValueError("Provide equally sized 1D signals, positive fps and search range")
    radius = max(1, round(max_lag_ms * fps / 1000))
    # Use identical time support at every candidate lag so missing endpoints
    # cannot make one offset look artificially better.
    if len(mouth) < max(3 * radius, round(2 * fps)):
        return Alignment(None, None, None, 0.0, "insufficient_duration")
    baseline = mouth[radius:-radius]
    lags = np.arange(-radius, radius + 1)
    scores, coverage = [], []
    for lag in lags:
        candidate = audio[radius + lag:len(audio) - radius + lag]
        mask = np.isfinite(baseline) & np.isfinite(candidate)
        coverage.append(float(mask.mean()))
        x, y = baseline[mask], candidate[mask]
        if coverage[-1] < .65 or np.std(x) < 1e-6 or np.std(y) < 1e-6:
            scores.append(np.nan)
            continue
        scores.append(float(np.corrcoef(x, y)[0, 1]))
    scores = np.asarray(scores)
    if not np.isfinite(scores).any():
        return Alignment(None, None, None, max(coverage), "insufficient_activity_or_visibility")
    best = int(np.nanargmax(scores))
    peak = float(scores[best])
    # Adjacent lags naturally look similar, especially at high frame rates.
    rivals = scores[np.abs(lags - lags[best]) >= max(2, round(.12 * fps))]
    rivals = rivals[np.isfinite(rivals)]
    margin = float(peak - np.max(rivals)) if rivals.size else 0.0
    if best in (0, len(lags) - 1):
        status = "search_boundary"
    elif peak < .35 or margin < .045:
        status = "ambiguous"
    else:
        status = "estimated"
    offset = round(float(lags[best] * 1000 / fps), 2) if status == "estimated" else None
    return Alignment(offset, round(peak, 4), round(margin, 4), round(coverage[best], 3), status)


def analyze_segments(mouth, audio, fps, window_seconds=8, max_lag_ms=400):
    """Report whole-clip and non-overlapping segment estimates."""
    if window_seconds <= 0:
        raise ValueError("Window duration must be positive")
    overall = estimate_offset(mouth, audio, fps, max_lag_ms).to_dict()
    width = max(1, round(window_seconds * fps))
    segments = []
    for start in range(0, len(mouth), width):
        end = min(start + width, len(mouth))
        result = estimate_offset(mouth[start:end], audio[start:end], fps, max_lag_ms)
        segments.append({"start_s": round(start / fps, 3), "end_s": round(end / fps, 3), **result.to_dict()})
    return {"overall": overall, "segments": segments, "fps": fps, "max_lag_ms": max_lag_ms}
