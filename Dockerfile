FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt && \
    pip install --no-cache-dir --upgrade torchvision

# Pré-charge Faster-Whisper + Demucs + vérifie l'import Chatterbox au build
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')" && \
    python -c "import demucs.pretrained; demucs.pretrained.get_model('htdemucs')" && \
    python -c "from chatterbox.mtl_tts import ChatterboxMultilingualTTS; print('CHATTERBOX_IMPORT_OK')"

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
