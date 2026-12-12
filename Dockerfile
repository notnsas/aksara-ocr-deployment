FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GRADIO_SERVER_NAME="0.0.0.0" \
    GRADIO_SERVER_PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Install CPU-only PyTorch 2.8.0 + torchvision 0.23.0 first, plus gradio
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        torch==2.8.0 \
        torchvision==0.23.0 \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir "gradio>=5.0.0"

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# Bake the checkpoints into the image: the repo keeps them in Git LFS, and a build
# that only has the pointer files would download ~66 MB from the Hub on every
# dyno start. Fetching them here moves that cost to build time.
RUN mkdir -p models \n && python -c "import app; app.ensure_hf_assets()"

# Pre-download EasyOCR detector & PARSeq repo so startup doesn't stall
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"

EXPOSE 7860

CMD ["python", "app.py", "--no-browser"]