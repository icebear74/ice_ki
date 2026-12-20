FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/huggingface \
    TRANSFORMERS_CACHE=/data/huggingface

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py runtime.py q8_runtime.py ./
COPY static ./static
COPY config ./config

EXPOSE 8080
USER 10001:10001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
