FROM python:3.12-slim-trixie AS base

ARG BENCHMARK_COLIBRI_VERSION=2.2.0
ARG COLIBRI_SHA256=b1e2bc8a650b2b216e17357614cfcb4355a83fb9d3077d61f8e1d63beea14d72

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && curl --fail --location --retry 3 \
       "https://github.com/JustVugg/colibri/releases/download/v${BENCHMARK_COLIBRI_VERSION}/colibri-v${BENCHMARK_COLIBRI_VERSION}-linux-x86_64.tar.gz" \
       --output /tmp/colibri.tar.gz \
    && echo "${COLIBRI_SHA256}  /tmp/colibri.tar.gz" | sha256sum --check \
    && mkdir /opt/colibri \
    && tar -xzf /tmp/colibri.tar.gz -C /opt/colibri \
    && rm /tmp/colibri.tar.gz \
    && python /opt/colibri/coli serve --help >/dev/null

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY benchmark.py chat.py research.py .
ENV PYTHONUNBUFFERED=1 BENCHMARK_COLIBRI_VERSION=${BENCHMARK_COLIBRI_VERSION}
ENTRYPOINT ["python", "/app/benchmark.py"]

FROM node:22-bookworm-slim AS sdk
WORKDIR /sdk
RUN npm install --no-audit --no-fund @openai/codex-sdk@0.179.0 @openai/codex@0.179.0

FROM base AS cloud
COPY --from=sdk /usr/local/bin/node /usr/local/bin/node
COPY --from=sdk /sdk/node_modules ./node_modules
COPY cloud.mjs .
ENTRYPOINT ["python", "/app/research.py", "cloud"]

FROM base AS local
