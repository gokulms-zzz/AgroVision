# AgroVision — Docker fallback (Hugging Face Spaces / Render / any host)
# Build:  docker build -t agrovision:latest .
# Run:    docker run -p 8501:8501 agrovision:latest
#
# The ~256 MB context-prior model is deliberately NOT in the image (GitHub /
# Docker Hub file caps).  On first container start, app.py retrains it with a
# progress message (see scripts/train_phase5.py) and then serves normally.
FROM python:3.13-slim

WORKDIR /app

# System deps needed by matplotlib / joblib / streamlit at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# Streamlit runs headless behind the platform's proxy.
ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "app.py", \
     "--server.headless=true", "--server.port=8501", \
     "--server.enableCORS=false"]
