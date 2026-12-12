"""Gradio web UI for the Aksara Javanese CRNN OCR.

Uses the best checkpoint found in training logs: v3.3.1, epoch 17,
real validation CER = 0.1585 (models/models_v3.3.1/best_aksara_jawa_v3.3.1.pth).
"""

import argparse
import os
import sys
import threading
import urllib.request
from pathlib import Path

# Imported before torch on purpose: the ZeroGPU package refuses to initialise once CUDA has
# been touched, so it has to be the first CUDA-aware import in the process.
try:  # ZeroGPU Spaces refuse to start unless a function is decorated with @spaces.GPU
    import spaces
except ImportError:  # local runs have no spaces package
    class _LocalSpaces:
        @staticmethod
        def GPU(*args, **kwargs):
            if args and callable(args[0]):
                return args[0]
            return lambda function: function

    spaces = _LocalSpaces()

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import inference as core  # noqa: E402  (shared model/decode/transliteration helpers)

HF_REPO_ID = "Hamusssss12/hanacaraka-parseq-v3.3"      # aset v3.3.1
HF_REPO_ID_V6_4 = "Hamusssss12/aksara-ocr-v6-4"        # aset v6.4

V6_4_DIR = ROOT / "models" / "models_v6_4"
DEFAULT_MODEL = V6_4_DIR / "best_main_v6_4.pth"        # finetuned (PARSeq)
DEFAULT_VOCAB = V6_4_DIR / "vocab_v6_4.json"

# Label yang muncul di dropdown model.
MODEL_LABELS = {
    "best_main_v6_4.pth": "v6.4 finetuned - PARSeq pra-latih "
                          "(val CER 0.0948 | test CER 0.1323)",
    "best_baseline_v6_4.pth": "v6.4 base - CNN+BiLSTM dari nol "
                              "(val CER 0.1098 | test CER 0.1523)",
    "best_aksara_jawa_v5.pth": "v5 - korpus sintetis 60k teks nyata (val CER 0.0404)",
    "best_aksara_jawa_v3.3.1.pth": "v3.3.1 - pipeline lama (val CER 0.1585)",
}

# (berkas lokal, repo HF, nama berkas di repo, ukuran minimum yang wajar)
HF_ASSETS = [
    (DEFAULT_MODEL, HF_REPO_ID_V6_4, "best_main_v6_4.pth", 10_000),
    (V6_4_DIR / "best_baseline_v6_4.pth", HF_REPO_ID_V6_4, "best_baseline_v6_4.pth", 10_000),
    (DEFAULT_VOCAB, HF_REPO_ID_V6_4, "vocab_v6_4.json", 200),
    (ROOT / "models" / "models_v3.3.1" / "best_aksara_jawa_v3.3.1.pth",
     HF_REPO_ID, "best_aksara_jawa_v3.3.1.pth", 10_000),
    (ROOT / "models" / "models_v3.3.1" / "vocab_v3.3.1.json",
     HF_REPO_ID, "vocab_v3.3.1.json", 200),
]

# Memory guards: big scans make the EasyOCR detector allocate several GB.
MAX_SIDE_DEFAULT = 1280
MAX_REGIONS = 80

# YOLOv8 line detector (one class: text_line), fine-tuned on aksara page lines.
# Not carried in git: .gitignore drops models/**/*.pt and .gitattributes routes *.pt
# through Git LFS, which actions/checkout does not fetch by default. Downloaded on
# first use instead, exactly like the HF checkpoints above.
DETECTOR_FILENAME = "line_detector_best.pt"
DETECTOR_WEIGHTS = Path(os.environ.get(
    "AKSARA_DETECTOR_WEIGHTS",
    str(ROOT / "models" / "line_detector" / DETECTOR_FILENAME),
))
# Tried in order. Our own Hub repo first; the upstream GitHub copy is a fallback so
# the mode keeps working before/independently of that upload.
DETECTOR_URLS = [
    url for url in (
        os.environ.get("AKSARA_DETECTOR_URL"),
        f"https://huggingface.co/{HF_REPO_ID_V6_4}/resolve/main/{DETECTOR_FILENAME}",
        "https://raw.githubusercontent.com/cindykusumaningrum44-web/ocr-aksara-jawa/main/best.pt",
    ) if url
]

LOCK = threading.Lock()
_STATE = {"models": {}, "reader": None, "reader_key": None, "yolo": None}


def ensure_hf_assets(model_path: Path = None, vocab_path: Path = None):
    """Download model & vocab from Hugging Face if missing or Git LFS pointer.

    LFS pointers are ~130 bytes, so anything smaller than `min_bytes` is treated as
    absent and fetched again.
    """
    assets = list(HF_ASSETS)
    known = {str(Path(item[0]).resolve()).lower() for item in assets}
    for extra in (model_path, vocab_path):
        if extra is None:
            continue
        extra = Path(extra)
        if str(extra.resolve()).lower() not in known:
            assets.append((extra, HF_REPO_ID_V6_4, extra.name, 200))

    for target_path, repo_id, filename, min_bytes in assets:
        target_path = Path(target_path)
        needs_download = (
            not target_path.exists()
            or target_path.stat().st_size < min_bytes
        )
        if needs_download:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
            print(f"Downloading {filename} from {repo_id} ...")
            urllib.request.urlretrieve(url, target_path)
            print(f"Saved {target_path} ({target_path.stat().st_size:,} bytes)")


def discover_checkpoints():
    """Every usable best-checkpoint, newest first, with its sibling vocab.

    v4/v4.1 are deliberately skipped: they are the three-tier split pipeline,
    not the single-head CRNN this UI decodes, so they would load but decode
    garbage.
    """
    choices = {}
    found = []
    for pattern in ("models/models_*/best_aksara_jawa_*.pth",
                    "models/models_*/best_main_*.pth",
                    "models/models_*/best_baseline_*.pth"):
        found.extend(ROOT.glob(pattern))

    for checkpoint in sorted(found, key=lambda path: path.stat().st_mtime, reverse=True):
        if checkpoint.stat().st_size < 10_000:
            continue
        folder = checkpoint.parent.name
        if folder.startswith(("models_v4", "models_v2")):
            continue
        if checkpoint.name in choices:
            continue
        vocabs = sorted(checkpoint.parent.glob("vocab*.json"))
        if not vocabs:
            continue
        label = MODEL_LABELS.get(
            checkpoint.name,
            f"{folder.replace('models_v', 'v')}  ({checkpoint.name})",
        )
        choices[label] = (checkpoint, vocabs[0])
    return choices


def get_model(model_path, vocab_path):
    """Load a checkpoint once; keep each selected model cached for reuse."""
    key = str(Path(model_path).resolve())
    with LOCK:
        if key not in _STATE["models"]:
            model, idx_to_char = core.load_model(Path(model_path), Path(vocab_path))
            _STATE["models"][key] = (model, idx_to_char)
        return _STATE["models"][key]


def get_reader(gpu):
    """EasyOCR line detector, created on first use (it is the slow part)."""
    with LOCK:
        key = bool(gpu)
        if _STATE["reader"] is None or _STATE["reader_key"] != key:
            import easyocr

            _STATE["reader"] = easyocr.Reader(["en"], gpu=key, verbose=False)
            _STATE["reader_key"] = key
        return _STATE["reader"]


def ensure_detector_weights():
    """Fetch the YOLO line detector if it is missing or a Git LFS pointer."""
    if DETECTOR_WEIGHTS.exists() and DETECTOR_WEIGHTS.stat().st_size >= 1_000_000:
        return DETECTOR_WEIGHTS
    DETECTOR_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in DETECTOR_URLS:
        try:
            print(f"Downloading YOLO line detector from {url} ...")
            urllib.request.urlretrieve(url, DETECTOR_WEIGHTS)
            size = DETECTOR_WEIGHTS.stat().st_size
            if size >= 1_000_000:
                print(f"Saved {DETECTOR_WEIGHTS} ({size:,} bytes)")
                return DETECTOR_WEIGHTS
            errors.append(f"{url} -> only {size:,} bytes")
        except Exception as error:
            errors.append(f"{url} -> {error}")
    raise RuntimeError(
        "Could not download the YOLO line detector. Tried: " + "; ".join(errors)
    )


def get_yolo_detector():
    """YOLOv8 line detector, created on first use (it is the slow part)."""
    with LOCK:
        if _STATE["yolo"] is None:
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError(
                    "ultralytics is required for the YOLO detector. "
                    "Install it with: pip install ultralytics"
                ) from error
            _STATE["yolo"] = YOLO(str(ensure_detector_weights()))
        return _STATE["yolo"]


def detect_lines_yolo(image_bgr, min_confidence=0.30):
    """One bounding box per text line from the fine-tuned YOLOv8 detector.

    Boxes come back already hugging the line, ordered top-to-bottom then
    left-to-right, in the same dict shape the rest of the pipeline expects.
    """
    model = get_yolo_detector()
    # Low internal threshold on purpose: `min_confidence` is the single gate, the
    # same way the EasyOCR branch filters afterwards. The detector's F1 peaks
    # around 0.43, so anything much below that admits false boxes.
    result = model.predict(image_bgr, conf=0.05, iou=0.5, verbose=False)[0]
    height, width = image_bgr.shape[:2]
    regions = []
    if result.boxes is not None:
        for box in result.boxes:
            x0, y0, x1, y1 = (int(v) for v in box.xyxy[0].tolist())
            score = float(box.conf[0])
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(width, x1), min(height, y1)
            if x1 <= x0 or y1 <= y0 or score < min_confidence:
                continue
            regions.append({
                "x0": x0, "y0": y0, "x1": x1, "y1": y1, "confidence": score,
            })
    regions.sort(key=lambda region: (region["y0"], region["x0"]))
    return regions[:MAX_REGIONS]


def crop_with_padding(image, x0, y0, x1, y1, pad_x_ratio=0.04, pad_y_ratio=0.20):
    """Same padding the CLI inference uses, so crops match its behaviour."""
    height, width = image.shape[:2]
    pad_x = max(5, int((x1 - x0) * pad_x_ratio))
    pad_y = max(8, int((y1 - y0) * pad_y_ratio))
    return (
        image[max(0, y0 - pad_y) : min(height, y1 + pad_y),
              max(0, x0 - pad_x) : min(width, x1 + pad_x)],
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(width, x1 + pad_x),
        min(height, y1 + pad_y),
    )


def split_lines_projection(gray):
    """Segment text lines from the ink profile, without any ML detector.

    The EasyOCR detector is trained on Latin text and often misses aksara
    lines, so this gives a usable fallback for clean scans/manuscript pages.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    profile = binary.sum(axis=1, dtype=np.float32) / 255.0
    if profile.max() <= 0:
        return []
    profile = np.convolve(profile, np.ones(5, np.float32) / 5, mode="same")

    threshold = max(1.0, profile.max() * 0.03)
    height, width = gray.shape[:2]
    min_gap = max(2, int(height * 0.012))
    min_height = max(4, int(height * 0.010))

    boxes, start, gap = [], None, 0
    for y, ink in enumerate(profile > threshold):
        if ink:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                if y - gap - start >= min_height:
                    boxes.append((start, y - gap))
                start, gap = None, 0
    if start is not None and height - start >= min_height:
        boxes.append((start, height - 1))

    return [
        {"x0": 0, "y0": top, "x1": width, "y1": bottom + 1, "confidence": 1.0}
        for top, bottom in boxes
    ][:MAX_REGIONS]


@spaces.GPU(duration=120)
def run_ocr(image, mode, min_confidence, max_side, detector_on_cpu,
            model_choice, checkpoints, model_path, vocab_path):
    # Inside a @spaces.GPU call the GPU exists, even though it is absent at start-up.
    if torch.cuda.is_available():
        core.DEVICE = torch.device("cuda")

    if image is None:
        raise gr.Error("Upload an image first.")

    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    if rgb.shape[2] == 4:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)

    # A dropdown selection wins; otherwise fall back to the --model argument.
    if checkpoints and model_choice in checkpoints:
        selected_model, selected_vocab = checkpoints[model_choice]
    else:
        selected_model, selected_vocab = Path(model_path), Path(vocab_path)

    try:
        model, idx_to_char = get_model(selected_model, selected_vocab)
    except Exception as error:
        raise gr.Error(f"Could not load {Path(selected_model).name}: {error}")

    # Tolerate stale browser tabs that still send the old boolean checkbox value.
    if isinstance(mode, bool):
        mode = "Auto (EasyOCR detector)" if mode else "Whole image (single line)"
    if isinstance(mode, (list, tuple)):
        mode = mode[0] if mode else "Auto (EasyOCR detector)"
    mode = str(mode or "Auto (EasyOCR detector)")

    # Downscale before detection so large scans cannot exhaust VRAM/RAM.
    max_side = int(max_side)
    height, width = rgb.shape[:2]
    if max(height, width) > max_side:
        scale = max_side / float(max(height, width))
        rgb = cv2.resize(
            rgb,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    height, width = rgb.shape[:2]

    if mode.startswith("Auto"):
        reader = get_reader(not detector_on_cpu and torch.cuda.is_available())
        detections = reader.readtext(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            detail=1,
            paragraph=False,
            canvas_size=max_side,
            mag_ratio=1.0,
            batch_size=1,
        )
        regions = [
            region
            for region in core.prepare_detections(detections, rgb.shape)
            if region["confidence"] >= min_confidence
        ][:MAX_REGIONS]
        source = "EasyOCR line detection"
        if not regions:
            regions = [{"x0": 0, "y0": 0, "x1": width, "y1": height, "confidence": 1.0}]
            source = "no region found -> whole image as one line"
    elif mode.startswith("YOLO"):
        try:
            regions = detect_lines_yolo(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                        min_confidence)
        except Exception as error:
            raise gr.Error(f"YOLO detector failed: {error}")
        source = "YOLO text_line detector"
        if not regions:
            regions = [{"x0": 0, "y0": 0, "x1": width, "y1": height, "confidence": 1.0}]
            source = "YOLO found no line -> whole image as one line"
    elif mode.startswith("Projection"):
        regions = split_lines_projection(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        source = "projection line split"
        if not regions:
            regions = [{"x0": 0, "y0": 0, "x1": width, "y1": height, "confidence": 1.0}]
            source = "no ink rows found -> whole image as one line"
    else:
        regions = [{"x0": 0, "y0": 0, "x1": width, "y1": height, "confidence": 1.0}]
        source = "single line (detector off)"

    canvas = Image.fromarray(rgb)
    rows, aksara_lines, latin_lines = [], [], []

    # A trained YOLO box already hugs the line, so the wide vertical pad that
    # suits the Latin detector would drag in the line below (and with it, spurious
    # suku/pangkon). Keep it tight for YOLO boxes only.
    pad_y_ratio = 0.06 if mode.startswith("YOLO") else 0.20
    pad_x_ratio = 0.03 if mode.startswith("YOLO") else 0.04

    for index, region in enumerate(regions, 1):
        crop, cx0, cy0, cx1, cy1 = crop_with_padding(
            rgb, region["x0"], region["y0"], region["x1"], region["y1"],
            pad_x_ratio=pad_x_ratio, pad_y_ratio=pad_y_ratio,
        )
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        aksara_text, latin_text = core.recognize(model, idx_to_char, gray)

        aksara_lines.append(aksara_text)
        latin_lines.append(latin_text)

        draw = ImageDraw.Draw(canvas)
        draw.rectangle((cx0, cy0, cx1, cy1), outline=(0, 200, 0), width=3)
        # Keep the label inside the canvas when the line sits at the very top.
        label_y = cy0 - 52 if cy0 - 52 >= 0 else cy0 + 6
        core.draw_label(canvas, (cx0, label_y), latin_text or "[empty]")

        rows.append(
            [
                index,
                f"{region['x0']},{region['y0']} {region['x1'] - region['x0']}x"
                f"{region['y1'] - region['y0']}",
                round(float(region["confidence"]), 3),
                aksara_text,
                latin_text,
            ]
        )

    joined_aksara = " ".join(part for part in aksara_lines if part)
    joined_latin = " ".join(part for part in latin_lines if part)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    status = (
        f"{len(rows)} line(s) | {source} | {width}x{height}px | "
        f"model `{Path(selected_model).name}` | device {core.DEVICE.type.upper()}"
    )
    return np.asarray(canvas), joined_aksara, joined_latin, rows, status


def reset():
    return None, "", "", [], ""


def build_ui(model_path, vocab_path):
    checkpoints = discover_checkpoints()
    default_choice = next(
        (label for label, (ckpt, _) in checkpoints.items()
         if Path(ckpt).resolve() == Path(model_path).resolve()),
        next(iter(checkpoints), None),
    )

    with gr.Blocks(title="Aksara Javanese OCR - CRNN") as demo:
        gr.Markdown(
            "# Aksara Javanese OCR\n"
            "CRNN trained on synthetic + real Javanese script (v6.4: 1.297 baris nyata, "
            "split 75/10/15 terkunci). Pick a checkpoint, then **upload** an image, "
            "**paste** from the clipboard, or **take a photo** with the webcam."
        )

        model_dropdown = gr.Dropdown(
            choices=list(checkpoints.keys()),
            value=default_choice,
            label="Model checkpoint",
            info="v6.4 base = CNN+BiLSTM dari nol, v6.4 finetuned = PARSeq pra-latih. "
                 "Keduanya kapasitasnya disamakan (~8,4 juta parameter), jadi "
                 "selisih CER mengukur manfaat transfer learning.",
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(
                    label="Input image (upload / clipboard / webcam)",
                    type="numpy",
                    sources=["upload", "clipboard", "webcam"],
                    height=320,
                )
                mode = gr.Radio(
                    choices=["Auto (EasyOCR detector)",
                             "YOLO line detector (aksara)",
                             "Projection split",
                             "Whole image (single line)"],
                    value="Auto (EasyOCR detector)",
                    label="Line segmentation",
                    info="YOLO is fine-tuned on aksara page lines; EasyOCR is a Latin "
                         "detector. Use 'Whole image' if you already crop one line. "
                         "The detector confidence slider matters most for YOLO "
                         "(its F1 peaks near 0.43).",
                )
                min_conf = gr.Slider(
                    0.0, 0.95, value=0.30, step=0.05,
                    label="Minimum detector confidence",
                )
                with gr.Accordion("Memory options", open=False):
                    max_side = gr.Slider(
                        640, 2400, value=MAX_SIDE_DEFAULT, step=80,
                        label="Downscale longest side to (px)",
                        info="Lower = less VRAM. Large scans are resized before detection.",
                    )
                    det_cpu = gr.Checkbox(
                        value=False,
                        label="Run detector on CPU (saves VRAM, slower)",
                    )
                with gr.Row():
                    run_btn = gr.Button("Recognise", variant="primary")
                    clear_btn = gr.Button("Clear")

            with gr.Column(scale=1):
                image_out = gr.Image(
                    label="Detected lines", type="numpy", height=320, interactive=False
                )
                aksara_out = gr.Textbox(
                    label="Aksara (Unicode)", lines=3, buttons=["copy"]
                )
                latin_out = gr.Textbox(
                    label="Latin transliteration", lines=3, buttons=["copy"]
                )
                status_out = gr.Markdown("")

        table_out = gr.Dataframe(
            headers=["#", "x,y wxh", "det conf", "Aksara", "Latin"],
            datatype=["number", "str", "number", "str", "str"],
            label="Per-line results",
            wrap=True,
            interactive=False,
        )

        gr.Markdown(
            f"**Checkpoint:** `{model_path}`  \n**Vocab:** `{vocab_path}`  \n"
            f"**Hugging Face Hub:** `{HF_REPO_ID}`  \n"
            "Model path can be overridden with `--model` / `--vocab` or the "
            "`AKSARA_MODEL_PATH` / `AKSARA_VOCAB_PATH` environment variables."
        )

        run_btn.click(
            run_ocr,
            inputs=[image_in, mode, min_conf, max_side, det_cpu,
                    model_dropdown, gr.State(checkpoints),
                    gr.State(str(model_path)), gr.State(str(vocab_path))],
            outputs=[image_out, aksara_out, latin_out, table_out, status_out],
        )
        clear_btn.click(reset, outputs=[image_in, aksara_out, latin_out, table_out, status_out])

    return demo


def main():
    default_port = int(
        os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", 7860))
    )
    parser = argparse.ArgumentParser(description="Gradio UI for Aksara Javanese OCR.")
    parser.add_argument(
        "--model", type=Path,
        default=Path(os.environ.get("AKSARA_MODEL_PATH", DEFAULT_MODEL)),
    )
    parser.add_argument(
        "--vocab", type=Path,
        default=Path(os.environ.get("AKSARA_VOCAB_PATH", DEFAULT_VOCAB)),
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
    )
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        default=bool(os.environ.get("SPACE_ID") or os.environ.get("RAILWAY_ENVIRONMENT")),
    )
    args = parser.parse_args()

    ensure_hf_assets(args.model, args.vocab)

    for path in (args.model, args.vocab):
        if not path.exists():
            raise SystemExit(f"Missing file: {path}")

    print(f"Loading {args.model.name} on {core.DEVICE.type.upper()} ...")
    get_model(args.model, args.vocab)
    print("Available checkpoints:")
    for label in discover_checkpoints():
        print(f"  - {label}")
    print("Model ready. Warming up EasyOCR detector ...")
    get_reader(torch.cuda.is_available())
    print(f"Starting UI at http://{args.host}:{args.port}")

    build_ui(args.model, args.vocab).queue().launch(
        theme=gr.themes.Soft(),
        server_name=args.host,
        server_port=args.port,
        inbrowser=not args.no_browser,
        show_error=True,
    )


if __name__ == "__main__":
    main()