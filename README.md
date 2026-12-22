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

These results measure controlled signal recovery only. The generated activity has a known common cause, simplifying the problem relative to real speech. The test suite also covers offset direction, silence, absent faces, unrelated signals, short inputs, and a shift that changes between scenes. Full per-case results are in [`demo/benchmark.json`](demo/benchmark.json).

## Real-video experiment

![Measured offsets and abstentions for real speech video](demo/real_video_results.png)

We ran the full FFmpeg, OpenCV and MediaPipe pipeline on four 16-second excerpts from two public speech recordings. Each excerpt was converted to 25 fps, and its audio was shifted by −240, −120, 0, +120 and +240 ms using FFmpeg before being analyzed as a new video. The same estimator and acceptance thresholds used for the synthetic experiment were retained. Two additional excerpts were tested after the initial pair to assess generalization.

| Measure | Result |
|---|---:|
| Real-video muxed cases | 20 |
| Accepted whole-clip estimates | 10/20 (50%) |
| Exact recovery of injected shift, relative to each accepted original clip's estimate | 10/10 |
| Abstained whole-clip estimates | 10/20 |
| Accepted eight-second segment estimates | 24/40 |

The two accepted excerpts had raw baseline offsets of +80 ms and +120 ms. These may reflect natural differences between mouth aperture and audio energy, native stream alignment or both. We therefore evaluate the **change in estimate relative to the original excerpt**, whose actual audiovisual offset is unknown. This establishes controlled shift sensitivity; absolute timing accuracy on unseen footage requires labeled synchronization ground truth. The two other excerpts had peak correlations below the acceptance threshold, so all ten variants were reported as ambiguous. The coverage result is important for judging this baseline's limitations.

### Real-video reproducibility

Source recordings (download locally; source and generated video files are excluded from version control):

- White House, [2016-09-17 weekly address](https://commons.wikimedia.org/wiki/File:20160917_POTUS_Weekly_Address_HD.webm) — public domain. Excerpts start at 14 s and 70 s.
- Wikitongues and Pau Mateo, [Pau speaking six languages](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Pau_speaking_French,_Lithuanian,_Italian,_English,_Spanish,_and_Catalan.webm) — [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Excerpts start at 30 s and 180 s. Changes for testing are clipping, resampling, encoding, and shifting the audio.

Save the recordings as `demo/video-tests/obama.webm` and `demo/video-tests/pau.webm`, then run:

```bash
python -m demo.real_video_benchmark --model face_landmarker.task --source obama demo/video-tests/obama.webm 14 --source pau demo/video-tests/pau.webm 30 --duration 16
python -m demo.real_video_benchmark --model face_landmarker.task --source obama_second demo/video-tests/obama.webm 70 --source pau_second demo/video-tests/pau.webm 180 --duration 16 --output demo/real_video_holdout.json
python -m pip install matplotlib
python -m demo.plot_real_video
```

The [initial results](demo/real_video_results.json) and [additional excerpt results](demo/real_video_holdout.json) include per-segment estimates and acceptance diagnostics. The source video recordings are not bundled.

## Engineering decisions and limitations

- **Face normalization:** dividing inter-lip distance by cheek width reduces changes in apparent face size. Multiple detected faces and missing faces are marked unavailable. The approach still depends on visible frontal-ish mouth geometry.
- **Time base:** audio is resampled to 16 kHz, then RMS is computed over each video frame period. The current decoder assumes constant frame rate and aligned stream start timestamps. Edited files with variable frame rates or differing stream start offsets need timestamp-aware decoding.
- **Alignment:** a bounded Pearson correlation search separates audio-leading/video-leading cases. Peak separation limits confident guesses on repetitive signals. Acceptance thresholds are engineering heuristics requiring calibration on labeled real clips.
- **QA workflow:** the report can flag timing drift by segment for review. Mouth aperture and loudness are imperfect proxies; phonetic mismatch, off-screen speech, background music, silence and multi-speaker audio can defeat the estimator.
- **Next evaluation:** acquire real video with independently labeled synchronization ground truth, compare against a phoneme/viseme or learned audiovisual model, and measure false acceptance alongside lag error and coverage.

## References

- [Google MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python)
- [FFmpeg documentation](https://ffmpeg.org/documentation.html)
