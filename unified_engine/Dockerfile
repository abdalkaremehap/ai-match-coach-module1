# Self-Contained Unified Module 1 Engine Dockerfile (Option B: Zero Private Base Images!)
# Builds cleanly on ANY teammate PC, RunPod, or Vast.ai from public PyTorch CUDA 12.1.
# Build from repo root:
#   docker build -t ai_match_module1_unified:latest -f unified_engine/Dockerfile .

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    YOLO_OFFLINE=1 \
    PYTHONPATH="/workspace/src:/app/tracker_service:/app/football_m1:/app/unified_engine" \
    LD_LIBRARY_PATH="/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cublas/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_cupti/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cufft/lib:/opt/conda/lib/python3.11/site-packages/nvidia/curand/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cusolver/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cusparse/lib:/opt/conda/lib/python3.11/site-packages/nvidia/nccl/lib:/opt/conda/lib/python3.11/site-packages/nvidia/nvjitlink/lib:/opt/conda/lib/python3.11/site-packages/nvidia/nvtx/lib:/opt/conda/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) Install Part 3 + ONNXRuntime-GPU + Stage 1/2/3.5 dependencies with strict numpy<2.0 ABI pin
COPY part3/requirements.txt /tmp/part3_requirements.txt
COPY part3/requirements-onnx.txt /tmp/part3_requirements_onnx.txt
RUN printf "numpy>=1.26.4,<2.0.0\n" > /tmp/constraints.txt && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/part3_requirements.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/part3_requirements_onnx.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt \
        "ultralytics==8.4.215" \
        "timm==1.0.31" \
        "pytorch_lightning==2.6.6" \
        "nltk==3.9.2" \
        "Cython>=3.0.0" \
        "lap==0.5.14" \
        "loguru>=0.7.2" \
        "huggingface_hub>=0.24.0" && \
    pip install --no-cache-dir --no-build-isolation "cython_bbox==0.1.5" && \
    rm -f /tmp/constraints.txt /tmp/part3_requirements.txt /tmp/part3_requirements_onnx.txt

# 2) Pre-cache baudm/parseq torch.hub repo inside image so runtime PARSeq loads 100% offline
RUN mkdir -p /opt/torch/hub /app/models /workspace/weights /app/tracker_service/checkpoints/osnet_soccernet && \
    git clone --depth 1 https://github.com/baudm/parseq.git /opt/torch/hub/baudm_parseq_main

# 3) Copy default code snapshot (all folders are live-mounted at runtime for instant editing!)
COPY detector_service/src /app/football_m1/src
COPY tracker_service /app/tracker_service
COPY unified_engine /app/unified_engine
COPY part3 /workspace

WORKDIR /app
