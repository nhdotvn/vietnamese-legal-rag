FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app/backend
COPY backend/requirements.txt backend/requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock \
    && groupadd --system app && useradd --system --gid app --home-dir /app app
COPY --chown=app:app backend/ ./
COPY --chown=app:app evaluation/ /app/evaluation/
RUN mkdir -p /app/backend/data/uploads /uploads && chown -R app:app /app/backend /uploads
USER app
EXPOSE 8000
CMD ["python", "-m", "scripts.serve"]
