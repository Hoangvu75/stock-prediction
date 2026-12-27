FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS base

FROM base AS lock
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups

FROM base
RUN useradd --uid 10001 --no-create-home app
COPY --from=lock /opt/venv /opt/venv
WORKDIR /app
COPY drift_report.py ./
ENV PATH=/opt/venv/bin:$PATH HOME=/tmp PYTHONUNBUFFERED=1 DO_NOT_TRACK=1
ARG GIT_COMMIT
RUN test -n "$GIT_COMMIT"
LABEL org.opencontainers.image.source=https://github.com/Hoangvu75/stock-prediction \
      org.opencontainers.image.revision=$GIT_COMMIT
USER 10001:10001
ENTRYPOINT ["python", "drift_report.py"]
