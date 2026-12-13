# Image produksi: hanya onnxruntime, tanpa PyTorch.
#
# Kenapa begini: di dyno/instance kecil, `import torch` saja sudah memakan
# 400-600 MB sebelum satu pun prediksi dihitung. Model yang sama diekspor ke
# ONNX, jadi inferensi cukup onnxruntime (~30-60 MB) plus OpenCV.
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    GRADIO_SERVER_PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 curl \
    && rm -rf /var/lib/apt/lists/*

# non-root
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir "gradio>=5.0.0"

COPY --chown=user . .

# Bobot ONNX diambil saat build (repo git tidak menyimpan bobot). Sudah dibekukan
# di image, jadi dyno tidak mengunduh apa pun ketika start.
RUN mkdir -p models \
 && python -c "import app; app.ensure_hf_assets()" \
 && python -c "import onnxruntime, pathlib; \
p=pathlib.Path('models/models_v6_4_1'); \
print('model siap:', sorted(f.name for f in p.glob('*.onnx')))"

EXPOSE 7860

CMD ["python", "app.py", "--no-browser"]
