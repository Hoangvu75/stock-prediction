# Two images from one file: the default runs the pipeline steps, and VARIANT=training adds Git and DVC,
# which record the data that a model learns from.
ARG VARIANT=app

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS base

FROM base AS lock
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never
WORKDIR /build
COPY pyproject.toml uv.lock ./

FROM lock AS build
RUN uv sync --locked --no-default-groups --no-install-project
COPY README.md ./
COPY src ./src
RUN uv build --wheel --out-dir /dist

FROM lock AS build-dvc
RUN UV_PROJECT_ENVIRONMENT=/opt/dvc uv sync --locked --only-group dvc

FROM base AS app
# LightGBM needs OpenMP
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home app
COPY --from=build /opt/venv /opt/venv

FROM app AS training
RUN apt-get update \
    && apt-get install --yes --no-install-recommends git openssh-client \
    && rm -rf /var/lib/apt/lists/*
# Apart from the project's own libraries, which must be the same in both images
COPY --from=build-dvc /opt/dvc /opt/dvc
ENV PATH=$PATH:/opt/dvc/bin

FROM ${VARIANT}
# In a layer of its own: a change of the code then adds kilobytes, not the libraries again
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv --mount=from=build,source=/dist,target=/dist \
    uv pip install --python /opt/venv --no-deps --no-cache --compile-bytecode /dist/*.whl
WORKDIR /app
COPY config ./config
# What `explain-moves` asks and which model; the graded questions stay out
COPY moves/prompt.txt moves/settings.yaml ./moves/
COPY params.yaml ./
RUN install --directory --owner=app --group=app data
# HOME: the only place that stays writable when the root file system is read-only
ENV PATH=/opt/venv/bin:$PATH HOME=/tmp PYTHONUNBUFFERED=1 GIT_PYTHON_REFRESH=quiet \
    MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
# The image has no Git repository, and a model must be traceable to its code
ARG GIT_COMMIT
RUN test -n "$GIT_COMMIT"
ENV STOCK_PREDICTION_COMMIT=$GIT_COMMIT
LABEL org.opencontainers.image.source=https://github.com/Hoangvu75/stock-prediction \
      org.opencontainers.image.revision=$GIT_COMMIT
USER 10001:10001
ENTRYPOINT ["stock-prediction"]
