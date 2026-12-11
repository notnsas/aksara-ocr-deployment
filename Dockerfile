FROM python:3.11-slim

# Hindari interactive prompt & buffering log Python
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GRADIO_SERVER_NAME="0.0.0.0" \
    GRADIO_SERVER_PORT=7860

# Install system dependencies (dibutuhkan oleh OpenCV & EasyOCR)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Buat non-root user (wajib untuk Hugging Face Spaces & keamanan container)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy requirements terlebih dahulu agar layer cache Docker optimal
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy seluruh project (app.py, inference.py, folder models/, dll.)
COPY --chown=user . .

# Pre-download model detektor EasyOCR ('en') saat build agar tidak download ulang saat container start
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"

EXPOSE 7860

CMD ["python", "app.py", "--no-browser"]