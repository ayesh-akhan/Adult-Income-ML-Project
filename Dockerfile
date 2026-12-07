# API container (e.g. Hugging Face Spaces -> SDK: Docker, or Render). Listens on port 7860.
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY adult_utils.py .
COPY api ./api
COPY models/best_model.joblib models/model_info.json models/choices.json ./models/
EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
