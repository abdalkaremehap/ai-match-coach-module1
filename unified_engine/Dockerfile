# Unified Single-Container Module 1 Engine (Stages 1 -> 5 + PARSeq + PAUSED_REFINED)
# Base: ai_match_stage3:latest (PyTorch 2.4.1 CUDA 12.1 + ORT-GPU + numpy 1.26.4 + Part 3 deps)
# Copies untouched weights & offline PARSeq cache from football-m1:latest and clean tracker from gp-tracking-slim:latest.

FROM ai_match_stage3:latest

ENV TORCH_HOME=/opt/torch \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    YOLO_OFFLINE=1 \
    PYTHONPATH="/workspace/src:/app/tracker_service:/app/football_m1:/app/unified_engine"

# System build tools only for cython_bbox wheel build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Pin numpy<2.0 strictly so onnxruntime-gpu & cython_bbox stay ABI-clean
RUN printf "numpy>=1.26.4,<2.0.0\n" > /tmp/constraints.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt \
        "ultralytics==8.4.215" \
        "timm==1.0.31" \
        "pytorch_lightning==2.6.6" \
        "nltk==3.9.2" \
        "Cython>=3.0.0" \
        "lap==0.5.14" \
        "loguru>=0.7.2" && \
    pip install --no-cache-dir --no-build-isolation "cython_bbox==0.1.5" && \
    rm -f /tmp/constraints.txt

# Copy untouched Teammate A weights, offline PARSeq torch.hub repo, and jersey inference helpers
COPY --from=football-m1:latest /app/models /app/models
COPY --from=football-m1:latest /opt/torch /opt/torch
COPY --from=football-m1:latest /app/src/__init__.py /app/football_m1/src/__init__.py
COPY --from=football-m1:latest /app/src/jersey /app/football_m1/src/jersey
COPY --from=football-m1:latest /app/src/infer /app/football_m1/src/infer

# Copy clean Teammate B tracker service (12 runtime files + OSNet best_model.pth)
COPY --from=gp-tracking-slim:latest /app /app/tracker_service

WORKDIR /app
