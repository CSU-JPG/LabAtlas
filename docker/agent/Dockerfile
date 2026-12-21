FROM python:3.12.16-slim-bookworm

RUN groupadd --gid 1000 benchmark \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash benchmark \
    && install -d -m 0755 -o benchmark -g benchmark /workspace
RUN --mount=type=bind,source=wheels,target=/wheels \
    python -m pip install --no-index --no-deps --no-cache-dir /wheels/*.whl
COPY simbench/ /opt/labatlas/simbench/
COPY --chmod=0555 codex /opt/labatlas/.tools/codex
COPY --chmod=0555 codex-code-mode-host /opt/labatlas/.tools/codex-code-mode-host
COPY --chmod=0555 bwrap /opt/labatlas/.tools/codex-resources/bwrap
RUN ln -s /opt/labatlas/.tools/codex /usr/local/bin/codex && test -x /usr/local/bin/codex
LABEL org.labatlas.codex.version="0.171.0"

ENV PYTHONPATH=/opt/labatlas PYTHONDONTWRITEBYTECODE=1 HOME=/home/benchmark
USER 1000:1000
WORKDIR /workspace
CMD ["sleep", "infinity"]
