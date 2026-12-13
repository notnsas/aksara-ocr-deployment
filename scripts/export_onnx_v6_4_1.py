"""Export models_v6_4_1/best_main_v6_4_1.pth to ONNX (fp32 + int8).

Same procedure as export_onnx_v6_4.py, but for the v6.4.1 weights and with a short
verification (8 images) so it stays cheap while a training run is going.
"""
from __future__ import annotations
import sys
from pathlib import Path
import cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import inference as core

MODELS_DIR = ROOT / "models" / "models_v6_4_1"
VOCAB = MODELS_DIR / "vocab_v6_4_1.json"
CHECKPOINT = "best_main_v6_4_1.pth"
VAL_IMAGES = Path(r"D:\Code\Kuliah\CNN\ocr-aksara\data\manual_label_dataset_v2_dup_50\images")
VERIFY_IMAGES = 8


def preprocess(image_bgr):
    gray = core.preprocess_crop(image_bgr)
    prepared = core.fit_line(gray)
    rgb = cv2.cvtColor(prepared, cv2.COLOR_GRAY2RGB)
    tensor = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(tensor).permute(2, 0, 1).unsqueeze(0)


def decode(logits, idx_to_char):
    indices = logits.argmax(axis=2)[0].tolist()
    out, prev = [], -1
    for i in indices:
        if i != prev and i != 0:
            out.append(idx_to_char.get(str(i), ""))
        prev = i
    return "".join(out)


class ExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        features = self.model.crnn.model.cnn(images)
        features = features.mean(dim=2).permute(0, 2, 1)
        logits = self.model.crnn.model.rnn(features)
        return torch.nn.functional.log_softmax(logits, dim=2)


def main():
    model, idx_to_char = core.load_model(MODELS_DIR / CHECKPOINT, VOCAB)
    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, core.IMAGE_HEIGHT, core.IMAGE_WIDTH)
    fp32 = MODELS_DIR / "best_main_v6_4_1.onnx"
    torch.onnx.export(ExportWrapper(model), dummy, str(fp32),
                      input_names=["images"], output_names=["logits"],
                      dynamic_axes=None, opset_version=17, do_constant_folding=True,
                      dynamo=False)
    print(f"fp32: {fp32.name} {fp32.stat().st_size/1e6:.1f} MB")

    from onnxruntime.quantization import QuantType, quantize_dynamic
    int8 = MODELS_DIR / "best_main_v6_4_1_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    print(f"int8: {int8.name} {int8.stat().st_size/1e6:.1f} MB")

    import onnxruntime as ort
    model, idx_to_char = core.load_model(MODELS_DIR / CHECKPOINT, VOCAB)
    model = model.cpu().eval()
    sess = {t: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            for t, p in (("fp32", fp32), ("int8", int8))}
    cocok = {"fp32": 0, "int8": 0}
    total = 0
    for path in sorted(VAL_IMAGES.glob("*.jpg"))[:VERIFY_IMAGES]:
        image = cv2.imread(str(path))
        if image is None:
            continue
        x = preprocess(image)
        with torch.inference_mode():
            ref = decode(model(x).numpy(), idx_to_char)
        for tag, session in sess.items():
            if decode(session.run(None, {"images": x.numpy()})[0], idx_to_char) == ref:
                cocok[tag] += 1
        total += 1
    for tag in cocok:
        print(f"  cocok dengan torch ({tag}): {cocok[tag]}/{total}")


if __name__ == "__main__":
    main()
