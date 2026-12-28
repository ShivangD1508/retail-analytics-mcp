# syntax=docker/dockerfile:1
# Guarded retail-analytics MCP server over streamable HTTP, API key required.
#   make docker-up        (see docker-compose.yml and the README section "Run in Docker")

# ---- build: install the package into a venv and build the sample warehouse ----
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
# Behind a TLS-inspecting proxy, pass its CA as a build secret: it is used for this step only
# and never stored in the image (docker build --secret id=ca_bundle,src=proxy-ca.crt .).
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -s /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi; \
    pip install ".[otel,charts]"
COPY scripts ./scripts
# Synthetic data with the Olist schema; mount your own warehouse at /data instead.
ARG ORDERS=50000
RUN python scripts/generate_sample_data.py --orders "$ORDERS" --out /tmp/raw \
 && python scripts/load_warehouse.py --raw /tmp/raw --db /data/warehouse.duckdb

# ---- runtime: no compilers, no source tree, no root ----
FROM python:3.12-slim
RUN useradd --system --uid 10001 --home-dir /tmp --shell /usr/sbin/nologin mcp \
 && mkdir /logs && chown mcp /logs && mkdir -m 0555 /data
COPY --from=build /opt/venv /opt/venv
# Owned by root, read-only for the server user: on top of DuckDB's read_only connection.
COPY --from=build --chmod=0444 /data/warehouse.duckdb /data/warehouse.duckdb
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp \
    RETAIL_MCP_DB=/data/warehouse.duckdb \
    RETAIL_MCP_HOST=0.0.0.0 RETAIL_MCP_PORT=8000 \
    RETAIL_MCP_AUDIT_LOG=/logs/audit.jsonl \
    RETAIL_MCP_TEMP_DIR=/tmp/duckdb RETAIL_MCP_TEMP_LIMIT=512MB
USER 10001
EXPOSE 8000
VOLUME ["/logs"]
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request as u, sys; sys.exit(u.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status != 200)"]
ENTRYPOINT ["retail-mcp", "--http"]
