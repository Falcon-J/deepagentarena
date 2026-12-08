FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --no-cache-dir ".[llm]"
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
