# SyncLens

**Local audiovisual timing diagnostics for dubbed-video quality assurance.**

When audio is shifted during dubbing or encoding, a reviewer must locate the affected scene and determine which stream leads. SyncLens estimates timing differences from mouth motion and audio activity, reports uncertain cases, and produces per-segment JSON for downstream QA tooling.

```mermaid
flowchart LR
    V[Local video] --> A[FFmpeg mono audio]
    V --> B[OpenCV frames]
    A --> C[Frame-aligned RMS]
    B --> D[MediaPipe landmarks]
    D --> E[Normalized lip aperture]
    C --> F[Bounded lag correlation]
    E --> F
    F --> G[Confidence gates]
    G --> H[Overall and segment JSON]
```

A positive offset indicates audio activity is delayed relative to mouth motion. Negative indicates audio leads. The estimator compares signals at candidate offsets, using identical visual time support, rejecting missing landmarks and flat signals. It checks both the strongest correlation and its separation from other plausible peaks. Ambiguous, underpowered and search-boundary results return a null offset. The score is a heuristic confidence measure.

## Quick start

Python 3.12 is recommended. All processing runs locally. The synthetic benchmark requires NumPy only.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m synclens benchmark --output demo/benchmark.json
```

Download the [official MediaPipe Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) separately, then analyze a constant-frame-rate video with a single visible speaker and aligned audio/video stream start times:

```bash
python -m synclens analyze my_clip.mp4 --model face_landmarker.task --output report.json
```

Use `--window 8` for eight-second segments and `--max-lag-ms 400` to control the search range. An optional `--ffmpeg` path overrides the bundled executable.

## Controlled experiment

![Known audio delay recovered with lag correlation](demo/alignment.png)

The reproducible synthetic experiment uses 20 random seeds, five injected offsets from −240 to +240 ms, two independent observation noise levels, and 8% random missing visual observations. At 25 frames per second, the time resolution is 40 ms.

| Measure | Result |
|---|---:|
| Total known-offset cases | 200 |
| Accepted estimates | 200 |
| Estimates within one frame | 200 |
| Median absolute error | 0 ms |

These results measure controlled signal recovery only. The generated activity has a known common cause, simplifying the problem relative to real speech. Real-world dubbing accuracy remains unmeasured. The test suite also covers offset direction, silence, absent faces, unrelated signals, short inputs, and a shift that changes between scenes. Full per-case results are in [`demo/benchmark.json`](demo/benchmark.json).

## Engineering decisions and limitations

- **Face normalization:** dividing inter-lip distance by cheek width reduces changes in apparent face size. Multiple detected faces and missing faces are marked unavailable. The approach still depends on visible frontal-ish mouth geometry.
- **Time base:** audio is resampled to 16 kHz, then RMS is computed over each video frame period. The current decoder assumes constant frame rate and aligned stream start timestamps. Edited files with variable frame rates or differing stream start offsets need timestamp-aware decoding.
- **Alignment:** a bounded Pearson correlation search separates audio-leading/video-leading cases. Peak separation limits confident guesses on repetitive signals. Acceptance thresholds are engineering heuristics requiring calibration on labeled real clips.
- **QA workflow:** the report can flag timing drift by segment for review. Mouth aperture and loudness are imperfect proxies; phonetic mismatch, off-screen speech, background music, silence and multi-speaker audio can defeat the estimator.
- **Next evaluation:** use consented, labeled single-speaker video with known injected timing offsets, compare against a phoneme/viseme or learned audiovisual model, and measure false acceptance alongside lag error.

## References

- [Google MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python)
- [FFmpeg documentation](https://ffmpeg.org/documentation.html)
