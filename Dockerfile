# syntax=docker/dockerfile:1.7
# DEID Flow app: web app + API + job runner, with Java 11, Spark NLP for Healthcare and CPU torch.
#
# Build (the JSL licence is a BuildKit secret: it installs spark-nlp-jsl and is never stored in the image):
#   docker build --secret id=jsl_license,src=secrets/license.json -t jsl-deid-flow .
# Run (everything the app keeps is in the /data volume; the licence can also be uploaded in the app):
#   docker run -d --name jsl-deid-flow -p 127.0.0.1:8501:8501 -v deidflow-data:/data jsl-deid-flow
# or: JSL_LICENSE=/path/to/licence.json docker compose up -d --build

FROM oven/bun:1 AS web
WORKDIR /web
COPY web/package.json web/bun.lock ./
RUN bun install --frozen-lockfile
COPY web/ ./
RUN bun run build

# Ubuntu 24.04 + Ubuntu's OpenJDK 11: Spark NLP's TensorFlow libraries need its newer C++
# runtime (on 22.04 they crash in tensorflow::random::New64). Python 3.10 (what the app is pinned to) from uv.
FROM ubuntu:24.04
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64 \
    DEIDFLOW_HOME=/data VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-11-jre-headless procps tini ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN uv python install 3.10 && uv venv --seed --python 3.10 /opt/venv && pip install --upgrade pip
RUN pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
# Spark NLP + Spark NLP for Healthcare, the versions of the licence
RUN --mount=type=secret,id=jsl_license,required=true \
    L=/run/secrets/jsl_license; k() { python -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$L" "$1"; }; \
    S=$(k SECRET); pip install "spark-nlp==$(k PUBLIC_VERSION)" "spark-nlp-jsl==$(k JSL_VERSION)" \
        --extra-index-url "https://pypi.johnsnowlabs.com/$S" 2>&1 | sed "s#$S#***#g"
# notebooks of a flow run in the app's Python: the Notebook job (nbclient + an IPython kernel) and JupyterLab (port 8888)
RUN pip install nbclient ipykernel jupyterlab openpyxl onnxruntime
WORKDIR /app
COPY deidflow/ deidflow/
COPY server/ server/
COPY stages/ stages/
COPY steps/ steps/
COPY vendor/ vendor/
COPY models/ models/
COPY presets/ presets/
COPY config.default.yaml downloads.yaml run.sh ./
COPY docker/requirements.txt docker/requirements.txt
COPY docker/entrypoint.sh /entrypoint.sh
COPY --from=web /web/dist web/dist
RUN chmod +x /entrypoint.sh && python -c "import sparknlp, sparknlp_jsl, torch, transformers, fastapi; print('spark-nlp', sparknlp.version(), '| torch', torch.__version__)"
VOLUME /data
EXPOSE 8501 8888
ENTRYPOINT ["tini", "--", "/entrypoint.sh"]
