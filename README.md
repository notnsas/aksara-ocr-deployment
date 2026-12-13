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
3. **Decoding** — CTC prefix beam search over the model's log-probabilities (the weights are
   unchanged; only the decoder is), merged on identical blank/repeat patterns so the beams hold
   distinct *label sequences* rather than duplicate paths.

| env var | default | meaning |
|---|---|---|
| `AKSARA_BEAM_WIDTH` | `8` | beams kept alive; `0` restores plain greedy argmax |
| `AKSARA_BEAM_TOP_CHARS` | `32` | characters expanded per beam per timestep; `0` = all |

Set them with `heroku config:set AKSARA_BEAM_WIDTH=0 -a ocr-aksara` to A/B greedy against
beam on the deployed app without a code change. Beam 8 costs roughly 47 ms per line on CPU
(measured at T=128, 115 classes), so a full page is still dominated by the CNN forward pass.

## Checkpoints available in the dropdown

| version | notes |
|---|---|
| **v6.4 finetuned** | default; PARSeq pra-latih, val CER **0.0948**, test CER **0.1323** (193 baris uji terkunci) |
| **v6.4 base** | pembanding dari nol (CNN 4 lapis + BiLSTM), val CER **0.1098**, test CER **0.1523** |
| v3.3.1 | pipeline lama; real validation CER **0.1585** (epoch 17) |
| v3.3.2 | follow-up of v3.3.1 |
| v3.3 | warm-start parent of v3.3.1 |
| v3.1 | earlier architecture iteration |
| v3 | earlier iteration |
| v5 | trained on the larger 60k synthetic set; its validation CER is **not** comparable (text-level leakage — the set reuses the validation strings), so treat its score as seen-text accuracy only |
| **v6** | mixed recipe on synthetic v2 + real, **text-level 80/5/15 split**; held-out test CER **0.157** (156 lines) |

The selector is populated by scanning `models/models_*/best_aksara_jawa_*.pth`,
`models/models_*/best_main_*.pth` and `models/models_*/best_baseline_*.pth`, so adding a
checkpoint folder here is enough to make it appear. The architecture is detected from the
checkpoint keys (`crnn.*` = PARSeq, `cnn.*`/`rnn.*` = the from-scratch baseline), so both
types can live in the same dropdown.

> **Fair comparison.** v6.4 base and v6.4 finetuned were trained with the same data,
augmentation, split and epoch budget, and their parameter counts were matched
(8.38 M vs 8.37 M), so the CER gap measures transfer learning rather than capacity.

Weights are served from two public Hub repos and downloaded only when the local file is
missing or is still a Git LFS pointer:

| repo | contents |
|---|---|
| `Hamusssss12/aksara-ocr-v6-4` | `best_main_v6_4.pth`, `best_baseline_v6_4.pth`, `vocab_v6_4.json` |
| `Hamusssss12/hanacaraka-parseq-v3.3` | v3.3.1 weights + vocab |

## Input

The image box accepts three sources: **upload**, **clipboard paste**, and **webcam**
(a photo taken in the browser on desktop or phone). All three arrive as the same numpy
array, so the pipeline afterwards is identical.

## Input: unggah, tempel, kamera, dan crop manual

Kotak masukan sekarang `gr.ImageEditor`:

- **Kamera (ponsel/desktop)** - foto langsung. Cermin webcam dimatikan
  (`WebcamOptions(mirror_webcam=False)`) karena aksara yang dicerminkan bukan
  aksara, dan orientasi EXIF dari kamera ponsel diterapkan lewat
  `ImageOps.exif_transpose()` sebelum diproses. Tanpa dua hal itu, foto ponsel
  tampil miring atau terbalik.
- **Crop manual** - tarik kotak pada gambar (brush/eraser/layer dimatikan, jadi
  yang tersedia hanya crop). Hasil crop yang dipakai, bukan gambar aslinya.

## Inferensi: ONNX Runtime, bukan PyTorch

Image produksi **tidak memasang PyTorch**. Alasan: `import torch` saja memakan
400-600 MB RAM, sedangkan bobot model hanya ~33 MB - itu penyebab OOM/R14 di
instance kecil. Model yang sama diekspor ke ONNX (fp32 dan int8) dan dijalankan
`onnxruntime`, yang hemat puluhan MB.

| berkas | ukuran | catatan |
|---|---|---|
| `best_main_v6_4_1.onnx` | 33 MB | default, keluaran sama dengan `.pth` |
| `best_main_v6_4_1_int8.onnx` | 8.4 MB | kuantisasi INT8, ~97% baris identik |

Jalur `.pth` tetap ada kalau torch terpasang (mesin lokal/GPU); pemilihan
otomatis dari ekstensi berkas.

## Modes

- **Auto** — line detection, then recognition per line.
- **Projection** — split the page by horizontal ink projection instead of detection.
- **Whole image** — treat the whole upload as one line.

## Metrics caveat

Only the real validation split is quoted above. Numbers on synthetic data are not
generalisation numbers, and the honest comparison between versions is a per-string split
(not per-image) scored by one script on identical samples.

## Deploying to Heroku

The app is a container app (`heroku.yml` + `Dockerfile`), so no buildpack is needed.

```bash
heroku login                     # once per machine
heroku create ocr-aksara         # already exists -> skip
heroku stack:set container -a ocr-aksara
heroku container:login
git push heroku main             # uses the heroku.yml build definition
heroku open -a ocr-aksara
heroku logs --tail -a ocr-aksara
```

Automatic deploys: `.github/workflows/heroku.yml` builds and releases the image on every
push to `main`. It needs one repository secret, `HEROKU_API_KEY`
(`heroku authorizations:create` → copy the token → GitHub → Settings → Secrets and
variables → Actions). Without that secret the workflow is skipped, not failed.

Note: the free dyno has 512 MB of RAM. PyTorch plus EasyOCR fits, but only one process —
keep `WEB_CONCURRENCY=1` and do not enable multiple workers.

## Files

- `app.py` — Gradio interface
- `inference.py` — model loading, decoding and transliteration helpers
- `models/<version>/` — checkpoint plus matching vocabulary
- `heroku.yml`, `Dockerfile` — container deploy definition
- `.github/workflows/heroku.yml` — build + release on push to `main`
