# Экзаменатор: API (FastAPI) и чат (Streamlit) из одного образа.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY examiner ./examiner
COPY api ./api
COPY ui ./ui
COPY eval ./eval
COPY data ./data
COPY pytest.ini .
COPY tests ./tests

# var/ — память, сессии, журнал пилота, отзывы; монтируется томом, чтобы переживать пересборку
RUN useradd --create-home app && mkdir -p var && chown -R app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
