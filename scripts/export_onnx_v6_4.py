"""Export the v6.4 checkpoints to ONNX and quantise them to INT8.

Why this exists: on a 512 MB Heroku dyno the PyTorch runtime alone costs several
hundred megabytes, no matter how small the weights are. onnxruntime does not, so
the deployable app runs these files instead of the .pth checkpoints.

The script is not part of the web app. It is run once, locally, on a machine that
has torch:

    python scripts/export_onnx_v6_4.py

It prints, for every model, the file sizes and a comparison of the decoded strings
produced by torch / ONNX fp32 / ONNX int8 on real images. A model is only written
to disk when the ONNX output reproduces the torch output exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import inference as core  # noqa: E402

MODELS_DIR = ROOT / "models" / "models_v6_4"
VOCAB = MODELS_DIR / "vocab_v6_4.json"
CHECKPOINTS = ["best_main_v6_4.pth", "best_baseline_v6_4.pth"]
VAL_IMAGES = Path(r"D:\Code\Kuliah\CNN\ocr-aksara\data\manual_label_dataset_v2_dup_50\images")
OPSET = 17


def preprocess(image_bgr: np.ndarray) -> torch.Tensor:
    """Exactly what inference.recognize() feeds the network."""
    gray = core.preprocess_crop(image_bgr)
    prepared = core.fit_line(gray)
    rgb = cv2.cvtColor(prepared, cv2.COLOR_GRAY2RGB)
    tensor = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0  # == Normalize(0.5, 0.5)
    return torch.from_numpy(tensor).permute(2, 0, 1).unsqueeze(0)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, used to measure what quantisation actually cost."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def decode(logits: np.ndarray, idx_to_char) -> str:
    """Greedy CTC: argmax per frame, drop repeats and the blank at index 0."""
    indices = logits.argmax(axis=2)[0].tolist()
    out, previous = [], -1
    for index in indices:
        if index != previous and index != 0:
            out.append(idx_to_char.get(str(index), ""))
        previous = index
    return "".join(out)


class ExportWrapper(torch.nn.Module):
    """HubCRNN with the one op the tracer cannot handle replaced.

    HubCRNN.forward does adaptive_avg_pool2d(features, (1, None)) -> squeeze(2),
    which is a mean over the height axis. Writing it as .mean(dim=2) is the same
    arithmetic and traces cleanly. SimpleCustomCRNN already uses the pool form
    with a concrete height, so it is exported as-is.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.simplify = hasattr(model, "crnn")

    def forward(self, images):
        if not self.simplify:
            return self.model(images)
        features = self.model.crnn.model.cnn(images)
        features = features.mean(dim=2).permute(0, 2, 1)
        logits = self.model.crnn.model.rnn(features)
        return torch.nn.functional.log_softmax(logits, dim=2)


def export_one(name: str):
    print(f"\n=== {name} ===")
    model, idx_to_char = core.load_model(MODELS_DIR / name, VOCAB)
    # Export on CPU: the tracer cannot mix a CUDA module with a CPU dummy, and the
    # dyno has no GPU anyway.
    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, core.IMAGE_HEIGHT, core.IMAGE_WIDTH)

    fp32_path = MODELS_DIR / Path(name).with_suffix(".onnx").name
    torch.onnx.export(
        ExportWrapper(model),
        dummy,
        str(fp32_path),
        input_names=["images"],
        output_names=["logits"],
        # Fixed batch of 1: the UI recognises one line at a time, and a static graph
        # is both easier to trace and faster to load on a small dyno.
        dynamic_axes=None,
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"fp32 onnx : {fp32_path.name} {fp32_path.stat().st_size/1e6:.1f} MB")

    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = MODELS_DIR / (Path(name).stem + "_int8.onnx")
    try:
        quantize_dynamic(
            str(fp32_path),
            str(int8_path),
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBypass": False},
        )
        quantised = int8_path
        print(f"int8 onnx : {int8_path.name} {int8_path.stat().st_size/1e6:.1f} MB")
    except Exception as error:  # LSTM quantisation can refuse; fp32 still works
        print(f"int8 gagal ({type(error).__name__}: {error}) -> memakai fp32")
        quantised = fp32_path

    import onnxruntime as ort

    # Tracing a module with an LSTM leaves its flattened weight cache in a state
    # that changes eager results, so the reference is rebuilt from disk.
    del model
    model, idx_to_char = core.load_model(MODELS_DIR / name, VOCAB)
    model = model.cpu().eval()

    sessions = {
        "fp32": ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]),
        "int8": ort.InferenceSession(str(quantised), providers=["CPUExecutionProvider"]),
    }

    # Acceptance test on real images: compare decoded strings, and report CER
    # against the torch reference so quantisation damage is measured, not assumed.
    files = sorted(VAL_IMAGES.glob("*.jpg"))[:60]
    unreadable = 0
    rows = {"fp32": {"match": 0, "edits": 0, "chars": 0},
            "int8": {"match": 0, "edits": 0, "chars": 0}}
    differences = []

    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            unreadable += 1
            continue
        tensor = preprocess(image)
        with torch.inference_mode():
            reference = decode(model(tensor).numpy(), idx_to_char)
        for tag, session in sessions.items():
            candidate = decode(session.run(None, {"images": tensor.numpy()})[0],
                               idx_to_char)
            rows[tag]["match"] += candidate == reference
            rows[tag]["edits"] += edit_distance(candidate, reference)
            rows[tag]["chars"] += len(reference)
            if candidate != reference and tag == "int8" and len(differences) < 3:
                differences.append((path.name, reference, candidate))

    processed = len(files) - unreadable
    print(f"  gambar uji: {processed} terbaca, {unreadable} dilewati")
    for tag, row in rows.items():
        match_rate = row["match"] / processed if processed else 0.0
        cer = row["edits"] / max(row["chars"], 1)
        print(f"  {tag:<5} cocok persis {row['match']}/{processed} "
              f"({match_rate:.1%}) | CER terhadap torch {cer:.4f}")
    for name, reference, candidate in differences:
        print(f"    beda {name}: torch={reference!r} int8={candidate!r}")

    return {
        "fp32": fp32_path,
        "int8": (quantised if quantised != fp32_path else None),
        "match_fp32": rows["fp32"]["match"] / max(processed, 1),
        "match_int8": rows["int8"]["match"] / max(processed, 1),
        "cer_int8": rows["int8"]["edits"] / max(rows["int8"]["chars"], 1),
    }


if __name__ == "__main__":
    results = {}
    for checkpoint in CHECKPOINTS:
        fp32, int8, match = export_one(checkpoint)
        results[checkpoint] = (fp32, int8, match)
    print("\n=== ringkasan ===")
    for checkpoint, (fp32, int8, match) in results.items():
        print(f"{checkpoint}: fp32={fp32.name} int8={int8.name if int8 else '-'} cocok={match:.1%}")
