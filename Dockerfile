FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src/ src/
COPY configs/ configs/
COPY results/ results/

RUN pip install --no-cache-dir ".[api,dashboard]"

EXPOSE 8000 8501

CMD ["uvicorn", "adcausal.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
