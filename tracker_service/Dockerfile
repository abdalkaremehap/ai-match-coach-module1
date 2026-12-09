FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/REID:/app/GTA:/app/tracker:/app/optmizations:/app/balltrack \
    CKPT_PATH=/app/checkpoints/osnet_soccernet/best_model.pth

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt \
    && pip install --no-cache-dir --no-build-isolation cython_bbox==0.1.5

COPY tracker /app/tracker
COPY GTA /app/GTA
COPY optmizations /app/optmizations
COPY balltrack /app/balltrack
COPY REID /app/REID
COPY checkpoints /app/checkpoints
COPY run_tracker.py /app/run_tracker.py

ENTRYPOINT ["python", "/app/run_tracker.py"]
