FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY nimbus_ml ./nimbus_ml
COPY bench.py .
CMD ["python", "-m", "nimbus_ml.main"]
