FROM python:3.11-slim

WORKDIR /app

# System libraries required by OpenCV / MediaPipe on headless Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

COPY requirements-render.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt

COPY morpheus/ ./morpheus/
COPY runs/exp1/morpheus_best.pt ./runs/exp1/morpheus_best.pt
COPY web_demo.py Morpheus_Paper.pdf ./

EXPOSE 8080

CMD ["sh", "-c", "uvicorn web_demo:app --host 0.0.0.0 --port ${PORT:-8080}"]
