# SadaPulse

Urdu podcast emotion, clip by clip. Upload an episode CSV and SadaPulse returns a
per-clip emotion, a five-minute emotion trend and a timeline.

**Live app:** https://sadapulse.streamlit.app

## What it is

A 12-class emotion classifier over frozen `intfloat/multilingual-e5-base` text
vectors: `[CLS]` pooling, L2-normalised, 256 tokens, then a two-layer MLP
(768 → 256 → 128 → 12). Weights, label map and the full encoder contract live in
`weights/`.

Measured on 40 held-out episodes (6,211 clips, 3-seed configuration): **macro-F1
0.127, UAR 0.123**. It predicts `neutral` well and the rare emotions (sarcasm,
contempt, excited) poorly — that is the honest result of the study this app comes
from, not a deployment bug. It is a research demo, not a production annotator.

## Upload contract

| Required  | Either                                         |
| --------- | ---------------------------------------------- |
| `start_s` | `human_transcript` (preferred) or `transcript` |

`segment_id`, `end_s`, `duration_s` and `episode` are optional and improve the
timeline and ordering. Any other columns are ignored. Nothing is stored: the file
is processed in memory for the session.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

First run downloads the ~1.1 GB encoder and caches it; after that, 150 clips embed
in about two seconds on CPU.

## Notes

- CPU-only by design; the requirements pin `torch==2.15.0+cpu` so the build does
  not pull ~2.3 GB of CUDA packages.
- No corpus, no audio and no annotations are in this repository.
- The encoder, prefix, pooling and normalisation are read from
  `weights/config.json`; changing any of them by hand silently changes the
  predictions.
- The research pipeline behind these weights (data audit, splits, ablations,
  report) is in the Phase 2 repository.
