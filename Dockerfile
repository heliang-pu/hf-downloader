FROM python:3.11-slim

ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir \
      "huggingface_hub[hf_transfer]" \
      "fastapi" \
      "uvicorn[standard]"

WORKDIR /app
COPY app/ /app/

ENV HF_HOME=/data/cache \
    HF_HUB_DISABLE_XET=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    DOWNLOAD_ROOT=/data/downloads \
    DATA_DIR=/data/state

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
