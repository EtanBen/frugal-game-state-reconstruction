# Image CPU sous Ubuntu. Trois cibles :
#   base    : Ubuntu + Python + venv
#   export  : base + PyTorch CPU + ultralytics (pour exporter un modèle en ONNX)
#   runtime : base + onnxruntime (cible par défaut, la plus légère)
FROM ubuntu:24.04 AS base
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /app

FROM base AS export
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-export.txt .
RUN pip install -r requirements-export.txt
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libxcb1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
COPY src ./src

FROM base AS runtime
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src ./src