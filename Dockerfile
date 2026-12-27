FROM python:3.12.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src DEVRESOLVE_LOAD_ENV=false MODEL_MODE=local MODEL_ENABLED=false
WORKDIR /app
COPY requirements-server.txt requirements-server.txt
RUN python -m pip install --no-cache-dir -r requirements-server.txt \
    && python -m pip check
COPY src/devresolve_server src/devresolve_server
COPY data/corpus.json data/metrics.json data/
COPY data/catalog/public.json data/catalog/
RUN python -m devresolve_server validate \
    && python -m devresolve_server build \
    && chmod -R a+rX,a-w data/generated
USER 10001:10001
EXPOSE 8000
CMD ["sh", "-c", "exec python -m uvicorn devresolve_server.main:app --app-dir src --host 0.0.0.0 --port ${PORT:-8000} --no-access-log --no-proxy-headers"]
