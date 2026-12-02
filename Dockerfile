FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    SPRINTVISION_WORKDIR=/models \
    YOLO_CONFIG_DIR=/models/ultralytics-config

# OpenCV's standard PyPI wheel needs these shared libraries in a slim Debian image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app /models \
    && chown -R appuser:appuser /app /models

WORKDIR /app
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
    # Pin the CPU-only PyTorch build for a CPU-only benchmark container. \
    && python -m pip install torch==2.10.0 torchvision==0.25.0 \
       --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements.txt

COPY --chown=appuser:appuser app.py engine.py hpc_system.py form_analysis.py portrait_converter.py benchmark_runner.py video_runner.py ./
COPY --chown=appuser:appuser README.md PROPOSAL_NOTES.md ./

USER appuser
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)" || exit 1

CMD ["python", "-m", "streamlit", "run", "/app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
