---
title: 3.3.1 Aksara
emoji: 🐨
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
---

# Aksara Jawa OCR — demo

Line-level optical character recognition for Javanese script (aksara Jawa), with a
model selector so several checkpoints can be compared on the same image.

## How it works

1. **Line detection** — EasyOCR finds text lines in the uploaded page.
2. **Recognition** — each line is resized to 64×512 greyscale and decoded by a PARSeq CRNN
   (`baudm/parseq`) whose output layer is sized to the checkpoint's vocabulary.

## Checkpoints available in the dropdown

| version | notes |
|---|---|
| **v3.3.1** | default; real validation CER **0.1585** (epoch 17) |
| v3.3.2 | follow-up of v3.3.1 |
| v3.3 | warm-start parent of v3.3.1 |
| v3.1 | earlier architecture iteration |
| v3 | earlier iteration |
| v5 | trained on the larger 60k synthetic set; its validation CER is **not** comparable (text-level leakage — the set reuses the validation strings), so treat its score as seen-text accuracy only |
| **v6** | mixed recipe on synthetic v2 + real, **text-level 80/5/15 split**; held-out test CER **0.157** (156 lines) |

The selector is populated by scanning `models/models_*/best_aksara_jawa_*.pth`, so adding a
checkpoint folder here is enough to make it appear.

## Modes

- **Auto** — line detection, then recognition per line.
- **Projection** — split the page by horizontal ink projection instead of detection.
- **Whole image** — treat the whole upload as one line.

## Metrics caveat

Only the real validation split is quoted above. Numbers on synthetic data are not
generalisation numbers, and the honest comparison between versions is a per-string split
(not per-image) scored by one script on identical samples.

## Files

- `app.py` — Gradio interface
- `inference.py` — model loading, decoding and transliteration helpers
- `models/<version>/` — checkpoint plus matching vocabulary
