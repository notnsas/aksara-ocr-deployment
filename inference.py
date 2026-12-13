import argparse
import heapq
import json
import math
import os
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# PyTorch OPSIONAL. Di dyno 512 MB runtime torch sendiri memakan 400-600 MB, jadi
# produksi memakai ONNX Runtime (onnxruntime + numpy, puluhan MB). Kalau torch ada
# (mesin lokal/GPU), jalur .pth tetap tersedia dan dipakai untuk bobot .pth.
try:
    import torch
    from torchvision import transforms
except ImportError:  # gambar produksi: hanya onnxruntime yang terpasang
    torch = None
    transforms = None

IMAGE_HEIGHT = 64
IMAGE_WIDTH = 512

if torch is not None:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    class _DeviceStub:
        """Pengganti core.DEVICE supaya app.py tidak peduli torch ada atau tidak."""
        type = "onnx"

    DEVICE = _DeviceStub()

# CTC decoding. 0 = greedy argmax (the old behaviour), >0 = prefix beam search.
# Read from the environment so the deployed app can be switched without a code change.
BEAM_WIDTH = int(os.environ.get("AKSARA_BEAM_WIDTH", "8"))
BEAM_TOP_CHARS = int(os.environ.get("AKSARA_BEAM_TOP_CHARS", "32"))


if torch is not None:

    class HubCRNN(torch.nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.crnn = torch.hub.load("baudm/parseq", "crnn", pretrained=False,
                                       trust_repo=True)  # torch >= 2.8 asks first
            in_features = self.crnn.model.rnn[1].linear.in_features
            self.crnn.model.rnn[1].linear = torch.nn.Linear(in_features, num_classes)

        def forward(self, images):
            features = self.crnn.model.cnn(images)
            features = torch.nn.functional.adaptive_avg_pool2d(features, (1, None))
            features = features.squeeze(2).permute(0, 2, 1)
            logits = self.crnn.model.rnn(features)
            return torch.nn.functional.log_softmax(logits, dim=2)


    # Practical default transliteration for common Javanese Unicode characters.
    # It is intentionally Latin-only so it can be rendered with ordinary fonts.
    AKSARA_BASE = {
        "\ua98f": "ka", "\ua991": "kha", "\ua992": "ga", "\ua993": "gha", "\ua994": "nga",
        "\ua995": "ca", "\ua996": "cha", "\ua997": "ja", "\ua999": "jha", "\ua99a": "nya",
        "\ua99b": "ta", "\ua99c": "tha", "\ua99d": "da", "\ua99e": "dha", "\ua99f": "na",
        "\ua9a0": "ta", "\ua9a1": "tha", "\ua9a2": "da", "\ua9a3": "dha", "\ua9a4": "na",
        "\ua9a5": "pa", "\ua9a6": "pha", "\ua9a7": "ba", "\ua9a8": "bha", "\ua9a9": "ma",
        "\ua9aa": "ya", "\ua9ab": "ra", "\ua9ad": "la", "\ua9ae": "wa", "\ua9af": "sha",
        "\ua9b1": "sa", "\ua9b2": "ha", "\ua984": "a", "\ua986": "i", "\ua988": "u",
        "\ua98c": "e", "\ua98e": "o",
    }

    SANDHANGAN = {
        "\ua9b6": "i", "\ua9b7": "ii", "\ua9b8": "u", "\ua9b9": "uu", "\ua9ba": "e",
        "\ua9bb": "ai", "\ua9bc": "\u0259", "\ua9bd": "r", "\ua9be": "ya", "\ua9bf": "ra",
        "\ua981": "ng", "\ua982": "r", "\ua983": "h", "\ua980": "m",
    }

    PANGKON = "\ua9c0"
    PUNCTUATION = {
        "\ua9c0": "",
        "\ua9c8": ",",
        "\ua9c9": ".",
        "\ua9c7": ":",
    }


def transliterate(text):
    """Convert common Javanese Unicode code points to readable Latin text."""
    text = unicodedata.normalize("NFC", text)
    output = []
    pending = None

    def flush_pending():
        nonlocal pending
        if pending is not None:
            output.append(pending)
            pending = None

    for char in text:
        if char in AKSARA_BASE:
            flush_pending()
            pending = AKSARA_BASE[char]
        elif char in SANDHANGAN:
            if pending is None:
                output.append(SANDHANGAN[char])
            else:
                vowel = SANDHANGAN[char]
                if vowel in {"i", "ii", "u", "uu", "e", "ai", "\u0259"}:
                    pending = pending[:-1] + vowel
                else:
                    pending += vowel
        elif char == PANGKON:
            if pending is not None:
                output.append(
                    pending[:-1] if pending.endswith("a") else pending
                )
                pending = None
        elif char in PUNCTUATION:
            flush_pending()
            output.append(PUNCTUATION[char])
        elif char == "\u200b":
            # Zero-width space emitted by the recogniser vocabulary; ignore it.
            flush_pending()
        else:
            flush_pending()
            if char.isspace() or char.isascii():
                output.append(char)
    flush_pending()
    return "".join(output).strip()


def decode_predictions(predictions, idx_to_char):
    indices = torch.argmax(predictions, dim=2)[0].tolist()
    decoded = []
    previous = -1
    for index in indices:
        if index != previous and index != 0:
            decoded.append(idx_to_char.get(str(index), ""))
        previous = index
    return "".join(decoded)


NEG_INF = float("-inf")


def _log_add(left, right):
    """Numerically safe log(exp(left) + exp(right))."""
    if left == NEG_INF:
        return right
    if right == NEG_INF:
        return left
    if left < right:
        left, right = right, left
    return left + math.log1p(math.exp(right - left))


def decode_predictions_beam(predictions, idx_to_char, beam_width=None,
                            top_chars=None, blank_idx=0, length_penalty=0.0):
    """CTC prefix beam search.

    Keeps the `beam_width` most probable *label sequences* alive instead of
    committing to the single best class at every timestep. Unlike a plain beam
    over timesteps this is CTC-aware: paths that differ only by blank/repeat
    patterns are merged, because they decode to the same string.

    Accepts a (T, V) matrix or a (1, T, V) torch tensor of log probabilities
    (the model already returns log_softmax, so nothing else is needed here).
    Pure Python on purpose: no numpy, so the same code runs anywhere.
    """
    if beam_width is None:
        beam_width = BEAM_WIDTH
    if top_chars is None:
        top_chars = BEAM_TOP_CHARS

    log_probs = predictions
    if hasattr(log_probs, "detach"):
        log_probs = log_probs.detach().cpu().tolist()
    elif hasattr(log_probs, "tolist"):
        log_probs = log_probs.tolist()
    if log_probs and isinstance(log_probs[0], (list, tuple)) and \
            log_probs[0] and isinstance(log_probs[0][0], (list, tuple)):
        log_probs = log_probs[0]

    if beam_width < 1 or not log_probs:
        return ""

    # (prefix, log-prob ending in blank, log-prob ending in non-blank)
    beams = [((), 0.0, NEG_INF)]

    for timestep in log_probs:
        blank_logp = timestep[blank_idx]
        if top_chars and top_chars < len(timestep):
            candidates = heapq.nlargest(top_chars, range(len(timestep)),
                                        key=timestep.__getitem__)
        else:
            candidates = range(len(timestep))

        next_blank = {}
        next_nonblank = {}
        for prefix, prob_blank, prob_nonblank in beams:
            total = _log_add(prob_blank, prob_nonblank)

            # Staying on this prefix by emitting blank.
            next_blank[prefix] = _log_add(
                next_blank.get(prefix, NEG_INF), total + blank_logp)

            for char in candidates:
                if char == blank_idx:
                    continue
                char_logp = timestep[char]
                if prefix and char == prefix[-1]:
                    # Repeat after a non-blank collapses into the same prefix,
                    # but only when no blank separates them.
                    next_nonblank[prefix] = _log_add(
                        next_nonblank.get(prefix, NEG_INF),
                        prob_nonblank + char_logp)
                    extended = prefix + (char,)
                    next_nonblank[extended] = _log_add(
                        next_nonblank.get(extended, NEG_INF),
                        prob_blank + char_logp)
                else:
                    extended = prefix + (char,)
                    next_nonblank[extended] = _log_add(
                        next_nonblank.get(extended, NEG_INF),
                        total + char_logp)

        scored = []
        for prefix in set(next_blank) | set(next_nonblank):
            prob_blank = next_blank.get(prefix, NEG_INF)
            prob_nonblank = next_nonblank.get(prefix, NEG_INF)
            scored.append((_log_add(prob_blank, prob_nonblank),
                           prefix, prob_blank, prob_nonblank))
        scored.sort(key=lambda item: item[0], reverse=True)
        beams = [(prefix, prob_blank, prob_nonblank)
                 for _, prefix, prob_blank, prob_nonblank in scored[:beam_width]]

    def final_score(beam):
        prefix, prob_blank, prob_nonblank = beam
        total = _log_add(prob_blank, prob_nonblank)
        if length_penalty:
            # Without this a beam search tends to prefer short output and
            # silently drops sandhangan. 0.0 = plain MAP.
            return total / (max(1, len(prefix)) ** length_penalty)
        return total

    best = max(beams, key=final_score)
    return "".join(idx_to_char.get(str(index), "") for index in best[0])


if torch is not None:

    class SimpleCustomCRNN(torch.nn.Module):
        """Baseline v6.4: CNN 4 lapis + BiLSTM 2 lapis + CTC, dilatih dari nol.

        Ini model pembanding pada notebook v6.4 (bukan PARSeq). Lebar BiLSTM-nya
        dibaca dari checkpoint, jadi arsitekturnya tidak perlu ditulis ulang di sini.
        """

        def __init__(self, num_classes, hidden_size=465):
            super().__init__()
            self.cnn = torch.nn.Sequential(
                torch.nn.Conv2d(3, 32, 3, padding=1), torch.nn.BatchNorm2d(32),
                torch.nn.ReLU(inplace=True), torch.nn.MaxPool2d(2, 2),
                torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.BatchNorm2d(64),
                torch.nn.ReLU(inplace=True), torch.nn.MaxPool2d(2, 2),
                torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.BatchNorm2d(128),
                torch.nn.ReLU(inplace=True), torch.nn.MaxPool2d((2, 1), (2, 1)),
                torch.nn.Conv2d(128, 256, 3, padding=1), torch.nn.BatchNorm2d(256),
                torch.nn.ReLU(inplace=True),
            )
            self.rnn = torch.nn.LSTM(256, hidden_size, num_layers=2,
                                     bidirectional=True, batch_first=True, dropout=0.1)
            self.fc = torch.nn.Linear(hidden_size * 2, num_classes)

        def forward(self, images):
            features = self.cnn(images)
            features = torch.nn.functional.adaptive_avg_pool2d(features, (1, None))
            features = features.squeeze(2).permute(0, 2, 1)
            sequence, _ = self.rnn(features)
            return torch.nn.functional.log_softmax(self.fc(sequence), dim=2)


def detect_architecture(state_dict):
    """Tentukan arsitektur dari nama kunci checkpoint, bukan dari nama berkas."""
    keys = list(state_dict)
    if any(key.startswith("crnn.") for key in keys):
        return "parseq"
    if any(key.startswith("cnn.") for key in keys) and any(key.startswith("rnn.") for key in keys):
        return "custom"
    raise RuntimeError(
        "Checkpoint ini bukan CRNN aksara yang dikenal (tidak ada awalan 'crnn.' "
        "maupun 'cnn.'/'rnn.'): " + ", ".join(keys[:3])
    )


class ONNXCRNN:
    """Pembungkus onnxruntime; antarmukanya dibuat mirip model torch.

    Dipakai produksi: tidak mengimpor torch sama sekali, jadi proses hanya memuat
    onnxruntime (puluhan MB) alih-alih runtime torch (ratusan MB).
    """

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def logits(self, tensor):
        return self.session.run(None, {self.input_name: tensor})[0]


def decode_predictions_np(logits, idx_to_char):
    """Greedy CTC untuk keluaran numpy (bentuk logika sama dengan versi torch)."""
    indices = np.asarray(logits).argmax(axis=2)[0].tolist()
    decoded, previous = [], -1
    for index in indices:
        if index != previous and index != 0:
            decoded.append(idx_to_char.get(str(index), ""))
        previous = index
    return "".join(decoded)


def load_model(model_path, vocab_path):
    with open(vocab_path, encoding="utf-8") as file:
        char_to_idx = json.load(file)
    idx_to_char = {str(index): char for char, index in char_to_idx.items()}

    if Path(model_path).suffix.lower() == ".onnx":
        import onnxruntime as ort

        session = ort.InferenceSession(str(model_path),
                                       providers=["CPUExecutionProvider"])
        print(f"Loaded {Path(model_path).name} (onnxruntime, "
              f"{len(char_to_idx) + 1} kelas)")
        return ONNXCRNN(session), idx_to_char

    if torch is None:
        raise RuntimeError(
            f"{Path(model_path).name} adalah bobot .pth dan torch tidak terpasang. "
            "Pakai berkas .onnx, atau pasang torch."
        )

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    state_dict = checkpoint["model_state"]
    num_classes = len(char_to_idx) + 1

    architecture = detect_architecture(state_dict)
    if architecture == "parseq":
        model = HubCRNN(num_classes).to(DEVICE)
    else:
        hidden_size = int(state_dict["rnn.weight_ih_l0"].shape[0]) // 4
        model = SimpleCustomCRNN(num_classes, hidden_size=hidden_size).to(DEVICE)

    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded {Path(model_path).name} ({architecture}, {num_classes} kelas)")
    return model, idx_to_char


def preprocess_crop(image):
    """Prepare a crop without changing the appearance learned during training."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    return np.asarray(gray, dtype=np.uint8)


def recognize(model, idx_to_char, image):
    """Recognize one preprocessed text-region crop with the CRNN.

    Jalur numpy/onnxruntime dan jalur torch memberi hasil yang sama: nilai piksel
    dinormalkan dengan (x/127,5 - 1), yaitu ToTensor() + Normalize(0,5; 0,5).
    """
    gray = preprocess_crop(image)
    prepared = fit_line(gray)
    rgb = cv2.cvtColor(prepared, cv2.COLOR_GRAY2RGB)
    tensor = (np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0)
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])

    if isinstance(model, ONNXCRNN):
        logits = model.logits(tensor)
        # decode_predictions_beam sudah menangani array numpy (pakai .tolist()).
        aksara_text = (decode_predictions_beam(logits, idx_to_char)
                       if BEAM_WIDTH > 0
                       else decode_predictions_np(logits, idx_to_char))
        return aksara_text, transliterate(aksara_text)

    with torch.inference_mode():
        prediction = model(torch.from_numpy(tensor).to(DEVICE))
    if BEAM_WIDTH > 0:
        aksara_text = decode_predictions_beam(prediction, idx_to_char)
    else:
        aksara_text = decode_predictions(prediction, idx_to_char)
    return aksara_text, transliterate(aksara_text)


def fit_line(gray):
    """Resize a cropped line without stretching it, then pad to model dimensions."""
    source_height, source_width = gray.shape[:2]
    scale = min(IMAGE_HEIGHT / source_height, IMAGE_WIDTH / source_width)
    resized_width = max(1, min(IMAGE_WIDTH, round(source_width * scale)))
    resized_height = max(1, min(IMAGE_HEIGHT, round(source_height * scale)))
    resized = cv2.resize(
        gray, (resized_width, resized_height), interpolation=cv2.INTER_CUBIC
    )
    canvas = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 255, dtype=np.uint8)
    y_offset = (IMAGE_HEIGHT - resized_height) // 2
    x_offset = 0
    canvas[y_offset : y_offset + resized_height, x_offset : x_offset + resized_width] = resized
    return canvas


def draw_label(image, box, text):
    draw = ImageDraw.Draw(image)
    x, y = box
    font_size = max(20, min(48, image.width // 35))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    draw.rectangle((left, top, right + 4, bottom + 2), fill=(255, 255, 255))
    draw.text((x + 2, y + 1), text, fill=(0, 0, 0), font=font)


def prepare_detections(detections, image_shape):
    """Keep EasyOCR regions independent for CRNN recognition."""
    image_height, image_width = image_shape[:2]
    candidates = []
    for points, _detected_text, confidence in detections:
        polygon = np.asarray(points, dtype=np.int32)
        x, y, width, height = cv2.boundingRect(polygon)
        if width < max(20, int(image_width * 0.015)):
            continue
        if height < max(12, int(image_height * 0.025)):
            continue
        candidates.append(
            {
                "x0": x,
                "y0": y,
                "x1": x + width,
                "y1": y + height,
                "confidence": confidence,
            }
        )

    return sorted(candidates, key=lambda box: (box["y0"], box["x0"]))


def annotate(image_path, output_path, model_path, vocab_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    try:
        import easyocr
    except ImportError as error:
        raise RuntimeError(
            "EasyOCR is required for text-region detection. Install it with: "
            "D:\\anaconda3\\envs\\deeplearning\\python.exe -m pip install easyocr"
        ) from error

    model, idx_to_char = load_model(model_path, vocab_path)
    reader = easyocr.Reader(["en"], gpu=DEVICE.type == "cuda")
    detections = reader.readtext(image, detail=1, paragraph=False)
    regions = prepare_detections(detections, image.shape)
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    annotated_lines = []

    if not regions:
        raise RuntimeError(
            "EasyOCR found no usable text regions. Try a tighter crop or improve image contrast."
        )

    for region_index, region in enumerate(regions, 1):
        x0, y0 = region["x0"], region["y0"]
        x1, y1 = region["x1"], region["y1"]
        width, height = x1 - x0, y1 - y0
        pad_x = max(5, int(width * 0.04))
        pad_y = max(8, int(height * 0.20))
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(image.shape[1], x1 + pad_x)
        y1 = min(image.shape[0], y1 + pad_y)

        aksara_text, latin_text = recognize(model, idx_to_char, image[y0:y1, x0:x1])
        annotated_lines.append(latin_text)

        draw = ImageDraw.Draw(canvas)
        draw.rectangle(
            (x0, y0, x1, y1),
            outline=(0, 180, 0),
            width=3,
        )
        draw_label(canvas, (x0, max(0, y0 - 52)), latin_text or "[empty]")
        print(
            f"Region {region_index}: CRNN Aksara={aksara_text!r} | "
            f"Latin={latin_text!r} | EasyOCR detector confidence={region['confidence']:.3f}"
        )

    print(f"CRNN Latin output: {' '.join(annotated_lines)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"Annotated image saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run CRNN OCR with Latin annotations.")
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--image", required=True, type=Path, help="Input image path.")
    parser.add_argument(
        "--model",
        type=Path,
        default=root / "models" / "models_v3" / "best_aksara_jawa_v3.pth",
        help="Checkpoint path.",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=root / "models" / "models_v3" / "vocab_v3.json",
        help="Vocabulary JSON path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "inferences" / "ocr_result.png",
        help="Annotated output image path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    annotate(args.image, args.output, args.model, args.vocab)

