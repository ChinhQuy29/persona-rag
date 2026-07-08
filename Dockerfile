FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# libgomp1 is required at runtime by faiss-cpu
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py persona.py rag.py schemas.py ./

# If you've already built the FAISS index locally, uncomment this to bake it
# into the image (App Runner has no persistent disk, so the index either needs
# to be baked in here, or fetched from S3 at container startup):
COPY data ./data

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]