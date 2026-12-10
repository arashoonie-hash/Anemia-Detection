# Gunakan base image Python 3.10 slim
FROM python:3.10-slim-bullseye

# Non-interactive apt
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Install dependensi sistem untuk OpenCV & komputasi numerik
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Salin dan install dependencies python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin source code proyek
COPY . .

# Ekspose port FastAPI
EXPOSE 8000

# Jalankan Uvicorn server
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

