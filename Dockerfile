FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY web ./web
COPY scripts ./scripts

ENV PYTHONPATH=/app/src
RUN python scripts/train.py

EXPOSE 8000
CMD ["uvicorn", "absa.api:app", "--host", "0.0.0.0", "--port", "8000"]
