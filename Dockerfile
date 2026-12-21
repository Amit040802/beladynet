# BeladyNet: reproducible CPU-only environment.
#
#   docker build -t beladynet .
#   docker run --rm -v "$PWD/results:/app/results" beladynet make all     # full pipeline
#   docker run --rm -p 8501:8501 beladynet make demo                       # dashboard
#
# The `base` stage holds only the toolchain and Python dependencies, so it can
# also be used as a development image (`docker build --target base ...`).

FROM python:3.11-slim AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake ninja-build git make \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r /tmp/requirements.txt

FROM base AS app
WORKDIR /app
COPY . .
RUN pip install -e . && make build
EXPOSE 8501
CMD ["make", "all"]
