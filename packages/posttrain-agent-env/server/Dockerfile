# posttrain_agent_env server. Build from packages/ so the broker package is in the context:
#   docker build -f posttrain-agent-env/server/Dockerfile -t posttrain-agent-env packages/
# Run with --privileged (or a profile that lets bwrap create namespaces and mount /proc):
#   docker run --privileged -p 8000:8000 -e PB_TUFT_URL=... -e PB_TUFT_API_KEY=... posttrain-agent-env
FROM docker.io/library/python:3.12-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends bubblewrap procps && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
ENV UV_EXCLUDE_NEWER=2026-12-05T00:00:00Z

COPY posttrain-broker /app/posttrain-broker
COPY posttrain-agent-env /app/posttrain-agent-env

# Server venv: the environment, the broker and mini-swe-agent.
RUN uv venv /app/.venv && uv pip install --python /app/.venv/bin/python /app/posttrain-broker[episode] /app/posttrain-agent-env
# Sandbox venv: only what the workspace scripts import, never the task libraries.
RUN uv venv /opt/sbx && uv pip install --python /opt/sbx/bin/python \
    -r /app/posttrain-broker/src/posttrain_broker/episode/sandbox-requirements.txt
# The sandbox is offline, so the small model's tokenizer is cached in the image.
RUN HF_HOME=/opt/hf /opt/sbx/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')"

RUN useradd -m runner
USER runner
ENV PATH="/app/.venv/bin:$PATH" PB_SANDBOX_PYTHON=/opt/sbx/bin/python PB_HF_HOME=/opt/hf PB_SANDBOX=bwrap
EXPOSE 8000
CMD ["python", "-m", "posttrain_agent_env.server.app", "--port", "8000"]
