FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache \
    TSB_PYTHON_ML=/opt/venvs/ml/bin/python \
    TSB_PYTHON_FM=/opt/venvs/fm/bin/python \
    TSB_PYTHON_TIREX=/opt/venvs/tirex/bin/python \
    TSB_PYTHON_MOIRAI=/opt/venvs/moirai/bin/python

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates libgomp1 libstdc++6 build-essential && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir uv==0.9.26 awscli==1.42.50

WORKDIR /app
COPY requirements/ requirements/
RUN uv python install 3.12 && \
    uv venv --python /usr/local/bin/python3.13 /opt/venvs/ml && \
    uv venv --python /usr/local/bin/python3.13 /opt/venvs/fm && \
    uv venv --python /usr/local/bin/python3.13 /opt/venvs/tirex && \
    uv venv --python 3.12 /opt/venvs/moirai

# Fargate tasks are CPU-only. Preinstall CPU wheels to avoid CUDA dependencies.
RUN uv pip install --python /opt/venvs/ml/bin/python torch==2.10.0 \
        --index-url https://download.pytorch.org/whl/cpu && \
    uv pip install --python /opt/venvs/fm/bin/python torch==2.10.0 \
        --index-url https://download.pytorch.org/whl/cpu && \
    uv pip install --python /opt/venvs/tirex/bin/python torch==2.15.0 \
        --index-url https://download.pytorch.org/whl/cpu && \
    uv pip install --python /opt/venvs/moirai/bin/python torch==2.4.1 \
        --index-url https://download.pytorch.org/whl/cpu

RUN uv pip install --python /opt/venvs/ml/bin/python -r requirements/ml.txt && \
    uv pip install --python /opt/venvs/fm/bin/python -r requirements/fm-general.txt && \
    uv pip install --python /opt/venvs/tirex/bin/python -r requirements/fm-tirex.txt && \
    uv pip install --python /opt/venvs/moirai/bin/python -r requirements/fm-moirai.txt && \
    rm -rf /tmp/uv-cache

COPY engine/ engine/
COPY tools/ tools/
COPY configs/models/ configs/models/
COPY configs/fm_training_data.json configs/fm_training_data.json
RUN mkdir -p configs/datasets data processed model_store/hf model_store/trained runs

ENTRYPOINT ["/opt/venvs/ml/bin/python", "-m", "tools.fargate_job"]
