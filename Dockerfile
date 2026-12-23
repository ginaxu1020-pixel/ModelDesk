# ModelDesk standalone CPU image.
FROM python:3.12-slim
WORKDIR /app
ARG MODELDESK_UID=1000
ARG MODELDESK_GID=1000
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HOME=/home/modeldesk \
    HF_HOME=/home/modeldesk/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ANONYMIZED_TELEMETRY=FALSE

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-hybrid.txt ./
# Install the CPU wheel before the remaining dependencies.
RUN pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt -r requirements-hybrid.txt && pip check

# Public deployment inputs are also used by the runtime fingerprint.
COPY Dockerfile docker-compose.yml .env.example ./
COPY api/ api/
COPY agents/ agents/
COPY core/ core/
COPY tooling/ tooling/
COPY memory/ memory/
COPY monitor/ monitor/
COPY evaluation/ evaluation/
COPY skills/ skills/
COPY config/ config/
COPY scripts/ scripts/
COPY data/mock_business.json data/mock_business.json
COPY data/openrouter_sources.json data/openrouter_sources.json
COPY data/knowledge/ data/knowledge/
RUN groupadd --gid "$MODELDESK_GID" modeldesk && \
    useradd --uid "$MODELDESK_UID" --gid "$MODELDESK_GID" --home-dir /home/modeldesk --create-home --no-log-init modeldesk && \
    mkdir -p /home/modeldesk/.cache /app/data/runtime /app/data/openrouter_v21 /app/data/eval /app/data/agent_demo /app/data/chroma_modeldesk && \
    chown -R modeldesk:modeldesk /home/modeldesk /app/data
USER modeldesk
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
