FROM python:3.15-slim

WORKDIR /app

# Install system dependencies for OCR fixture fonts, bash helpers, and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    curl \
    fonts-dejavu-core \
    fonts-ipafont-gothic \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY requirements.txt .
RUN uv pip install --system --no-cache --compile-bytecode -r requirements.txt

COPY . .

EXPOSE 8501

ENTRYPOINT ["streamlit", "run", "dashboard.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
