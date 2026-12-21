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
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import inference as core  # noqa: E402  (shared model/decode/transliteration helpers)

HF_REPO_ID = "Hamusssss12/hanacaraka-parseq-v3.3"      # aset v3.3.1
HF_REPO_ID_V6_4 = "Hamusssss12/aksara-ocr-v6-4"        # aset v6.4

V6_4_1_DIR = ROOT / "models" / "models_v6_4_1"
DEFAULT_MODEL = V6_4_1_DIR / "best_main_v6_4_1.pth"
DEFAULT_VOCAB = V6_4_1_DIR / "vocab_v6_4_1.json"
BBOX_ONNX_PATH = ROOT / "models" / "bbox_best.onnx"

# Label yang muncul di dropdown model.
MODEL_LABELS = {
    "best_main_v6_4_1.pth": "Finetuned - PARSeq + aug kuat (val CER 0.0861)",
    "best_baseline_v6_4_1.pth": "Base - CNN+BiLSTM dari nol, aug kuat "
                                "(val CER 0.1021)",
}

# (berkas lokal, repo HF, nama berkas di repo, ukuran minimum yang wajar)
HF_ASSETS = [
    (V6_4_1_DIR / "best_main_v6_4_1.pth", HF_REPO_ID_V6_4,
     "best_main_v6_4_1.pth", 10_000),
    (V6_4_1_DIR / "vocab_v6_4_1.json", HF_REPO_ID_V6_4, "vocab_v6_4_1.json", 200),
    (V6_4_1_DIR / "best_baseline_v6_4_1.pth", HF_REPO_ID_V6_4,
     "best_baseline_v6_4_1.pth", 10_000),
    (BBOX_ONNX_PATH, HF_REPO_ID_V6_4, "bbox_best.onnx", 1_000_000),
]

# Memory guards: big scans make the EasyOCR detector allocate several GB.
MAX_SIDE_DEFAULT = 1280
MAX_REGIONS = 80

LOCK = threading.Lock()
_STATE = {"models": {}, "reader": None, "reader_key": None, "bbox_session": None}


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


def get_bbox_session():
    """YOLOv8n ONNX text-line detector, cached once."""
    with LOCK:
        if _STATE["bbox_session"] is None:
            import onnxruntime as ort
            _STATE["bbox_session"] = ort.InferenceSession(
                str(BBOX_ONNX_PATH), providers=["CPUExecutionProvider"]
            )
        return _STATE["bbox_session"]


def _box_iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _dedupe_boxes(boxes, confidences, iou_threshold=0.25, h_overlap=0.80, center_factor=0.75):
    kept = []
    for index in sorted(range(len(boxes)), key=lambda i: confidences[i], reverse=True):
        cand = boxes[index]
        cand_w, cand_h = cand[2] - cand[0], cand[3] - cand[1]
        duplicate = False
        for kept_idx in kept:
            other = boxes[kept_idx]
            other_w, other_h = other[2] - other[0], other[3] - other[1]
            if min(cand_w, other_w) <= 0 or min(cand_h, other_h) <= 0:
                continue
            horizontal = (min(cand[2], other[2]) - max(cand[0], other[0])) / min(cand_w, other_w)
            vertical = (min(cand[3], other[3]) - max(cand[1], other[1])) / min(cand_h, other_h)
            if (cand_w >= cand_h) and (other_w >= other_h):
                center_dist = abs((cand[1] + cand[3]) / 2 - (other[1] + other[3]) / 2)
                same_axis = horizontal >= 0.90 and center_dist <= center_factor * min(cand_h, other_h)
            elif (cand_w < cand_h) and (other_w < other_h):
                center_dist = abs((cand[0] + cand[2]) / 2 - (other[0] + other[2]) / 2)
                same_axis = vertical >= 0.90 and center_dist <= center_factor * min(cand_w, other_w)
            else:
                same_axis = False
            if same_axis or (horizontal >= h_overlap and _box_iou(cand, other) >= iou_threshold):
                duplicate = True
                break
        if not duplicate:
            kept.append(index)
    return [(boxes[i], confidences[i]) for i in kept]


def _merge_line_boxes(boxes_with_conf, image_width, image_height, overlap=0.55, gap_ratio=0.30):
    def _merge_group(items, same_axis, gap_ok):
        merged = [(list(b), c) for b, c in items]
        changed = True
        while changed:
            changed = False
            for i in range(len(merged)):
                for j in range(i + 1, len(merged)):
                    (a, ca), (b, cb) = merged[i], merged[j]
                    if not same_axis(a, b) or not gap_ok(a, b):
                        continue
                    merged[i] = (
                        [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])],
                        max(ca, cb),
                    )
                    merged.pop(j)
                    changed = True
                    break
                if changed:
                    break
        return merged

    horiz = [(b, c) for b, c in boxes_with_conf if (b[2] - b[0]) >= (b[3] - b[1])]
    vert = [(b, c) for b, c in boxes_with_conf if (b[2] - b[0]) < (b[3] - b[1])]
    same_row = lambda a, b: min(a[3] - a[1], b[3] - b[1]) > 0 and (min(a[3], b[3]) - max(a[1], b[1])) / min(a[3] - a[1], b[3] - b[1]) >= overlap
    row_gap = lambda a, b: max(a[0], b[0]) - min(a[2], b[2]) <= gap_ratio * image_width
    same_col = lambda a, b: min(a[2] - a[0], b[2] - b[0]) > 0 and (min(a[2], b[2]) - max(a[0], b[0])) / min(a[2] - a[0], b[2] - b[0]) >= overlap
    col_gap = lambda a, b: max(a[1], b[1]) - min(a[3], b[3]) <= gap_ratio * image_height
    return _merge_group(horiz, same_row, row_gap) + _merge_group(vert, same_col, col_gap)


def _drop_edge_slivers(boxes_with_conf, image_width, image_height, edge_px=3, min_ratio=0.10):
    kept = []
    for box, conf in boxes_with_conf:
        w, h = box[2] - box[0], box[3] - box[1]
        if w >= h:
            is_sliver = (box[1] <= edge_px or box[3] >= image_height - edge_px) and h < min_ratio * image_height
        else:
            is_sliver = (box[0] <= edge_px or box[2] >= image_width - edge_px) and w < min_ratio * image_width
        if not is_sliver:
            kept.append((box, conf))
    return kept


def detect_lines_yolo_onnx(rgb, min_confidence=0.25, imgsz=640, iou_nms=0.45):
    """Detect text-line bounding boxes using the lightweight YOLOv8n ONNX model."""
    h, w = rgb.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    canvas[top:top + nh, left:left + nw] = resized

    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    sess = get_bbox_session()
    preds = sess.run(None, {sess.get_inputs()[0].name: tensor})[0][0].T
    conf_thresh = max(0.05, float(min_confidence))
    preds = preds[preds[:, 4] >= conf_thresh]
    if len(preds) == 0:
        return []

    cx, cy, bw, bh, scores = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3], preds[:, 4]
    xywh_nms = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(xywh_nms, scores.tolist(), conf_thresh, iou_nms)
    if len(indices) == 0:
        return []

    raw_boxes, raw_confs = [], []
    for idx in np.asarray(indices).flatten():
        x1 = max(0.0, min(float(w), (cx[idx] - bw[idx] / 2 - left) / scale))
        y1 = max(0.0, min(float(h), (cy[idx] - bh[idx] / 2 - top) / scale))
        x2 = max(0.0, min(float(w), (cx[idx] + bw[idx] / 2 - left) / scale))
        y2 = max(0.0, min(float(h), (cy[idx] + bh[idx] / 2 - top) / scale))
        if x2 > x1 and y2 > y1:
            raw_boxes.append([x1, y1, x2, y2])
            raw_confs.append(float(scores[idx]))

    items = _dedupe_boxes(raw_boxes, raw_confs)
    items = _merge_line_boxes(items, w, h)
    items = _drop_edge_slivers(items, w, h)
    regions = [
        {
            "x0": int(round(box[0])),
            "y0": int(round(box[1])),
            "x1": int(round(box[2])),
            "y1": int(round(box[3])),
            "confidence": float(conf),
        }
        for box, conf in items
    ]
    return sorted(regions, key=lambda r: (r["y0"], r["x0"]))[:MAX_REGIONS]


def crop_with_padding(image, x0, y0, x1, y1):
    """Same padding the CLI inference uses, so crops match its behaviour."""
    height, width = image.shape[:2]
    pad_x = max(5, int((x1 - x0) * 0.04))
    pad_y = max(8, int((y1 - y0) * 0.20))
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
def _as_image(value):
    """Array RGB (H, W, 3) dari apa pun yang dikirim widget.

    Foto ponsel dulu tampil miring karena kamera menyimpan rotasi di metadata
    EXIF, bukan di piksel: ImageOps.exif_transpose() menerapkannya lebih dulu.
    """
    if value is None:
        return None
    if isinstance(value, dict):          # gr.ImageEditor: pakai hasil crop
        value = value.get("composite") or value.get("background")
        if value is None:
            return None
    if isinstance(value, Image.Image):
        return np.asarray(ImageOps.exif_transpose(value).convert("RGB"))
    array = np.asarray(value)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    if array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2RGB)
    return array


def run_ocr(image, mode, min_confidence, max_side, detector_on_cpu,
            model_choice, checkpoints, model_path, vocab_path):
    # Inside a @spaces.GPU call the GPU exists, even though it is absent at start-up.
    if torch.cuda.is_available():
        core.DEVICE = torch.device("cuda")

    image = _as_image(image)
    if image is None:
        raise gr.Error("Upload an image first.")

    if isinstance(image, Image.Image):
        image = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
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

    if mode.startswith("Auto (YOLOv8n"):
        regions = detect_lines_yolo_onnx(rgb, min_confidence=min_confidence)
        source = "YOLOv8n ONNX bbox detection"
        if not regions:
            regions = [{"x0": 0, "y0": 0, "x1": width, "y1": height, "confidence": 1.0}]
            source = "no region found -> whole image as one line"
    elif mode.startswith("Auto"):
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

    for index, region in enumerate(regions, 1):
        crop, cx0, cy0, cx1, cy1 = crop_with_padding(
            rgb, region["x0"], region["y0"], region["x1"], region["y1"]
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


def _webcam_kwargs():
    """Cermin webcam dimatikan kalau versi Gradio mendukungnya.

    Bawaannya Gradio mencerminkan gambar webcam, sehingga aksara tampil terbalik
    dan model membaca huruf yang salah. Versi lama tidak punya WebcamOptions,
    jadi argumennya hanya dikirim kalau tersedia.
    """
    if hasattr(gr, "WebcamOptions"):
        for kw in ({"mirror": False}, {"mirror_webcam": False}):
            try:
                return {"webcam_options": gr.WebcamOptions(**kw)}
            except TypeError:
                continue
    return {"mirror_webcam": False}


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
                    **(_webcam_kwargs()),
                    height=320,
                )
                mode = gr.Radio(
                    choices=[
                        "Auto (YOLOv8n bbox)",
                        "Projection split",
                        "Auto (EasyOCR detector)",
                        "Whole image (single line)",
                    ],
                    value="Auto (YOLOv8n bbox)",
                    label="Line segmentation",
                    info="Default 'Auto (YOLOv8n bbox)' = lightweight ONNX text-line "
                         "detector (~12 MB). 'Projection split' = OpenCV ink profile. "
                         "'Auto (EasyOCR)' loads ~200 MB and may exceed 512 MB dyno quota.",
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
    # EasyOCR memakan ~200 MB begitu dimuat. Di dyno 512 MB, model PARSeq saja
    # sudah ~615 MB (120% kuota, 56x error R14), jadi memuat detektor saat boot
    # membuat proses kena R15 lalu crash berulang dan dyno restart terus.
    # Sekarang detektor hanya dimuat kalau mode 'Auto (EasyOCR)' benar-benar
    # dipilih, dan pemanasan saat boot hanya kalau diminta lewat env.
    if os.environ.get("AKSARA_WARM_DETECTOR") == "1":
        print("Warming up EasyOCR detector (AKSARA_WARM_DETECTOR=1) ...")
        get_reader(torch.cuda.is_available())
    else:
        print("Model ready. EasyOCR lazy-load, hanya pada mode "
              "'Auto (EasyOCR detector)'. Hemat ~200 MB.")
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